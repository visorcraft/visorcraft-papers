#![allow(unused)]
// T3 MongrelDB identity test. usage: identity <seed> <dbpath>
use mongreldb_core::query::Retriever;
use mongreldb_core::schema::{AnnOptions, AnnQuantization, ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions, Schema, TypeId};
use mongreldb_core::*;
use serde_json::{json, Value as J};
use std::collections::HashMap;
use std::sync::Arc;
fn bench_data_dir() -> String {
    std::env::var("MONGRELDB_ROUND2_DATA_DIR").unwrap_or_else(|_| {
        format!("{}/round2/data", std::env::var("MONGRELDB_BENCH_ROOT").unwrap_or_else(|_| ".".into()))
    })
}

#[derive(Clone)]
struct P { model: String, ver: String, sha: [u8; 32], map: Arc<HashMap<String, Vec<f32>>>, nan: bool }
impl EmbeddingProvider for P {
    fn provider_id(&self) -> &str { "emb" }
    fn model_id(&self) -> &str { &self.model }
    fn model_version(&self) -> &str { &self.ver }
    fn provider_version(&self) -> &str { "1" }
    fn dimension(&self) -> u32 { 384 }
    fn normalization(&self) -> EmbeddingNormalization { EmbeddingNormalization::L2 }
    fn preprocessing_version(&self) -> &str { "raw-v1" }
    fn model_artifact_sha256(&self) -> [u8; 32] { self.sha }
    fn embed(&self, r: EmbeddingRequest<'_>) -> std::result::Result<EmbeddingResponse, EmbeddingError> {
        Ok(EmbeddingResponse { vectors: r.texts.iter().map(|t| if self.nan { vec![f32::NAN; 384] } else { self.map[*t].clone() }).collect() })
    }
}
fn col(id: u16, n: &str, ty: TypeId, src: Option<EmbeddingSource>) -> ColumnDef {
    ColumnDef { id, name: n.into(), ty, flags: if id == 1 { ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY) } else { ColumnFlags::empty() }, default_value: None, embedding_source: src }
}
fn schema(gen: bool) -> Schema { schema_src(if gen { gen_src() } else { None }) }
#[allow(dead_code)]
fn gen_src() -> Option<EmbeddingSource> { Some(EmbeddingSource::GeneratedColumnSpec { spec: GeneratedEmbeddingSpec { provider_id: "emb".into(), model_id: "all-MiniLM-L6-v2".into(), model_version: "1".into(), source_columns: vec![2], input_template: String::new(), dimension: 384, normalization: EmbeddingNormalization::L2, failure_policy: EmbeddingFailurePolicy::AbortWrite } }) }
fn schema_src(src: Option<EmbeddingSource>) -> Schema {
    let _ = 0;
    let _gen_unused = false;
    // GLUE_START
    
    // GLUE_END
    Schema { schema_id: 1, columns: vec![col(1, "id", TypeId::Int64, None), col(2, "text", TypeId::Bytes, None), col(3, "emb", TypeId::Embedding { dim: 384 }, src)],
        indexes: vec![IndexDef { name: "ann".into(), column_id: 3, kind: IndexKind::Ann, predicate: None,
            options: IndexOptions { ann: Some(AnnOptions { m: 16, ef_construction: 100, ef_search: 100, quantization: AnnQuantization::Dense, ..Default::default() }), ..Default::default() } }], ..Schema::default() }
}
fn put(db: &Database, t: &str, rows: Vec<Vec<(u16, Value)>>) -> Result<Epoch> { let mut tx = db.begin(); tx.put_batch(t, rows)?; tx.commit() }
fn row(i: i64, s: &str, v: Option<Vec<f32>>) -> Vec<(u16, Value)> {
    let mut r = vec![(1, Value::Int64(i)), (2, Value::Bytes(s.as_bytes().to_vec()))]; if let Some(v) = v { r.push((3, Value::Embedding(v))); } r
}
fn ids(db: &Database, t: &str, docs: &[usize]) -> HashMap<RowId, i64> {
    let h = db.table(t).unwrap(); let mut g = h.lock(); g.ensure_indexes_complete().unwrap();
    docs.iter().copied().chain(90000..90020).filter_map(|i| g.lookup_pk(&Value::Int64(i as i64).encode_key()).map(|r| (r, i as i64))).collect()
}
fn raw(db: &Database, t: &str, v: Vec<f32>) -> std::result::Result<Vec<RowId>, String> {
    let h = db.table(t).unwrap(); let mut g = h.lock();
    g.retrieve(&Retriever::Ann { column_id: 3, query: v, k: 10 }).map(|h| h.into_iter().map(|x| x.row_id).collect()).map_err(|e| e.to_string())
}
fn hex(s: &str) -> [u8; 32] { let mut o = [0u8; 32]; for i in 0..32 { o[i] = u8::from_str_radix(&s[2*i..2*i+2], 16).unwrap(); } o }
fn rd(f: &str) -> Vec<Vec<f32>> { let b = std::fs::read(format!("{}/{f}", bench_data_dir())).unwrap(); b.chunks(1536).map(|c| c.chunks(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect()).collect() }


fn stored(db: &Database, tb: &str, id: i64, a: &Vec<f32>, b: &Vec<f32>) -> String {
    let h = db.table(tb).unwrap(); let mut x = h.lock(); x.ensure_indexes_complete().unwrap();
    let Some(rid) = x.lookup_pk(&Value::Int64(id).encode_key()) else { return "missing".into() };
    let s = x.snapshot(); let Some(r) = x.get(rid, s) else { return "missing".into() };
    let (kind, v) = match r.columns.get(&3) { Some(Value::Embedding(v)) => ("raw", v.clone()), Some(Value::GeneratedEmbedding(g)) => ("generated", g.vector.clone()), o => return format!("{o:?}") };
    let near = |z: &Vec<f32>| v.iter().zip(z).all(|(p,q)| (p-q).abs()<1e-4);
    format!("{kind}:{}", if near(a) {"model_A"} else if near(b) {"model_B"} else {"other"})
}
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let j: J = serde_json::from_slice(&std::fs::read(format!("{}/id.json", bench_data_dir())).unwrap()).unwrap();
    let n = j["n"].as_u64().unwrap() as usize; let t: Vec<String> = serde_json::from_value(j["texts"].clone()).unwrap();
    let (va, vb) = (rd("idA.f32"), rd("idB.f32"));
    let map = Arc::new(t.iter().cloned().zip(va.iter().cloned()).collect::<HashMap<_, _>>());
    let pa = P { model: "all-MiniLM-L6-v2".into(), ver: "1".into(), sha: hex(j["shaA"].as_str().unwrap()), map, nan: false };
    let db = Database::create(&path).unwrap();
    db.embedding_providers().register_new(Arc::new(pa.clone())).unwrap();
    db.create_table("gen", schema(true)).unwrap();
    put(&db, "gen", (0..50).map(|i| row(i, &t[i as usize], None)).collect()).unwrap();
    let mut o = vec![];
    let mut c = |case: &str, i: usize, r: Result<()>| { let st = if r.is_ok() { stored(&db, "gen", i as i64, &va[i], &vb[i]) } else { "-".into() };
        o.push(json!({"case": case, "outcome": match &r { Ok(_) => if st=="generated:model_A" {"accepted_but_overwritten_by_provider".to_string()} else {"foreign_vector_stored".to_string()}, Err(_) => "rejected".into() }, "stored": st, "err": r.err().map(|e| e.to_string())})); };
    let R_ = |i: usize| row(i as i64, &t[i], Some(vb[i].clone()));
    c("tx.put_batch raw", 100, put(&db, "gen", vec![R_(100)]).map(|_|()));
    c("tx.put raw", 101, { let mut tx = db.begin(); tx.put("gen", R_(101)).and_then(|_| tx.commit()).map(|_|()) });
    let rid = db.table("gen").unwrap().lock().lookup_pk(&Value::Int64(5).encode_key()).unwrap();
    c("tx update raw", 5, { let mut tx = db.begin(); tx.update_many("gen", vec![(rid, R_(5))]).and_then(|_| tx.commit()).map(|_|()) });
    c("bulk_load raw", 102, db.bulk_load("gen", vec![R_(102)]).map(|_|()));
    let tp = |r: Vec<(u16,Value)>| { let h = db.table("gen").unwrap(); let mut x = h.lock(); x.put(r)?; x.commit().map(|_|()) };
    c("Table.put raw", 103, tp(R_(103)));
    // forged provenance with the genuine identity object
    let genuine = { let h = db.table("gen").unwrap(); let x = h.lock(); let rid = x.lookup_pk(&Value::Int64(6).encode_key()).unwrap(); match x.get(rid, x.snapshot()).unwrap().columns.get(&3) { Some(Value::GeneratedEmbedding(g)) => (**g).clone(), _ => panic!() } };
    let F = |i: usize, foreign: bool| { let mut g = genuine.clone(); g.vector = vb[i].clone(); if foreign { g.metadata.semantic_identity.model_artifact_sha256 = [7;32]; } let mut r = row(i as i64, &t[i], None); r.push((3, Value::GeneratedEmbedding(Box::new(g)))); r };
    c("tx.put forged GeneratedEmbedding, genuine identity", 104, put(&db, "gen", vec![F(104,false)]).map(|_|()));
    c("bulk_load forged GeneratedEmbedding, genuine identity", 105, db.bulk_load("gen", vec![F(105,false)]).map(|_|()));
    c("Table.put forged GeneratedEmbedding, genuine identity", 106, tp(F(106,false)));
    c("Table.put forged GeneratedEmbedding, foreign artifact sha", 107, tp(F(107,true)));
    let after = db.retrieve_text("gen", 3, &t[n], TextSearchOptions::new(10)).map(|r| r.hits.len()).map_err(|e| e.to_string());
    println!("{}", json!({"cases": o, "retrieve_text_after": format!("{after:?}")}));
    let _ = (ids(&db,"gen",&[]), raw(&db,"gen",va[0].clone()));
}