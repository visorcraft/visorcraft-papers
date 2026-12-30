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
fn schema(gen: bool) -> Schema {
    // GLUE_START
    let src = if gen { Some(EmbeddingSource::GeneratedColumnSpec { spec: GeneratedEmbeddingSpec { provider_id: "emb".into(), model_id: "all-MiniLM-L6-v2".into(), model_version: "1".into(),
        source_columns: vec![2], input_template: String::new()  /* a {text} template fails when the source text contains braces */, dimension: 384, normalization: EmbeddingNormalization::L2, failure_policy: EmbeddingFailurePolicy::AbortWrite } }) } else { None };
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

fn main() {
    let a: Vec<String> = std::env::args().collect(); let seed: usize = a[1].parse().unwrap(); let path = &a[2];
    let j: J = serde_json::from_slice(&std::fs::read(format!("{}/id.json", bench_data_dir())).unwrap()).unwrap();
    let n = j["n"].as_u64().unwrap() as usize; let t: Vec<String> = serde_json::from_value(j["texts"].clone()).unwrap();
    let (va, vb) = (rd("idA.f32"), rd("idB.f32"));
    let mk = |v: &Vec<Vec<f32>>| Arc::new(t.iter().cloned().zip(v.iter().cloned()).collect::<HashMap<_, _>>());
    let pa = P { model: "all-MiniLM-L6-v2".into(), ver: "1".into(), sha: hex(j["shaA"].as_str().unwrap()), map: mk(&va), nan: false };
    let (mb, sha_b) = (mk(&vb), hex(j["shaB"].as_str().unwrap()));
    let pb = P { model: "all-MiniLM-L12-v2".into(), sha: sha_b, map: mb.clone(), ..pa.clone() };
    let pv = P { ver: "2".into(), sha: sha_b, map: mb.clone(), ..pa.clone() };
    let ps = P { sha: sha_b, map: mb.clone(), ..pa.clone() };
    let pnan = P { nan: true, ..pa.clone() };
    let docs: Vec<usize> = (0..n.saturating_sub(10)).filter(|i| i % 2 == seed % 2).collect();
    let docs: Vec<usize> = docs.into_iter().take(2000).collect();
    let qs: Vec<usize> = (n + seed * 100..n + seed * 100 + 100).collect();
    let fresh = &t[n - 1];
    let db = Database::create(path).unwrap();
    let mut out: Vec<J> = vec![];
    // plain column, vectors supplied by the application
    db.create_table("plain", schema(false)).unwrap();
    db.bulk_load("plain", docs.iter().map(|&i| row(i as i64, &t[i], Some(va[i].clone()))).collect()).unwrap();
    let m = ids(&db, "plain", &docs);
    let q = |tab: &str, f: &dyn Fn(usize) -> Vec<f32>, m: &HashMap<RowId, i64>, name: &str, mode: &str| -> J {
        let mut hits = vec![]; let mut err: Option<String> = None;
        for &i in &qs { match raw(&db, tab, f(i)) { Ok(h) => hits.push(json!([i - n, h.iter().map(|r| m[r]).collect::<Vec<_>>()])), Err(e) => { err = Some(e); break } } }
        json!({"mode": mode, "case": name, "err": err, "hits": hits}) };
    let long = |v: &Vec<f32>| { let mut x = v.clone(); x.extend_from_slice(v); x };
    out.push(q("plain", &|i| va[i].clone(), &m, "query_same_model", "raw"));
    out.push(q("plain", &|i| long(&va[i]), &m, "query_wrong_dim", "raw"));
    out.push(q("plain", &|i| vb[i].clone(), &m, "query_other_model", "raw"));
    out.push(json!({"mode": "raw", "case": "insert_wrong_dim", "err": put(&db, "plain", vec![row(99999, fresh, Some(long(&va[0])))]).err().map(|e| e.to_string())}));
    out.push(json!({"mode": "raw", "case": "insert_nan", "err": put(&db, "plain", vec![row(99998, fresh, Some(vec![f32::NAN; 384]))]).err().map(|e| e.to_string())}));
    out.push(json!({"mode": "raw", "case": "insert_other_model", "err": put(&db, "plain", vec![row(99997, fresh, Some(vb[n-1].clone()))]).err().map(|e| e.to_string())}));

    // managed (generated) column
    db.embedding_providers().register_new(Arc::new(pa.clone())).unwrap();
    db.create_table("gen", schema(true)).unwrap();
    for c in docs.chunks(100) { put(&db, "gen", c.iter().map(|&i| row(i as i64, &t[i], None)).collect()).unwrap(); }
    let m = ids(&db, "gen", &docs);
    let tq = |db: &Database, name: &str| -> J {
        let mut hits = vec![]; let mut err: Option<String> = None; let mut prov: Option<String> = None;
        let m = ids(db, "gen", &docs); let m = &m; for &i in &qs { match db.retrieve_text("gen", 3, &t[i], TextSearchOptions::new(10)) {
            Ok(r) => { prov = Some(format!("{}@{}", r.provenance.semantic_identity.model_id, r.provenance.semantic_identity.model_version)); hits.push(json!([i - n, r.hits.iter().map(|x| m[&x.row_id]).collect::<Vec<_>>()])) }
            Err(e) => { err = Some(e.to_string()); break } } }
        json!({"mode": "managed", "case": name, "err": err, "hits": hits, "provenance": prov}) };
    out.push(tq(&db, "query_same_model"));
    let stored = |db: &Database| db.count_for("gen", None).unwrap();
    let mut k = 0i64;
    let mut ins = |db: &Database, name: &str, v: Option<Vec<f32>>| -> J { k += 1; let before = stored(db); let e = put(db, "gen", vec![row(90000 + k, fresh, v)]).err().map(|e| e.to_string());
        json!({"mode": "managed", "case": name, "err": e, "rows_added": stored(db) - before}) };
    let reg = |g: u64, p: &P| db.embedding_providers().replace(g, Arc::new(p.clone()));
    out.push(json!({"mode": "managed", "case": "swap_hidden_same_version", "err": reg(1, &ps).err().map(|e| e.to_string())}));
    let g = reg(1, &pb).unwrap();
    out.push(tq(&db, "query_other_model")); out.push(ins(&db, "insert_other_model", None));
    let g = reg(g, &pv).unwrap();
    out.push(tq(&db, "query_other_version")); out.push(ins(&db, "insert_other_version", None));
    let g = reg(g, &pnan).unwrap();
    out.push(ins(&db, "insert_nan", None));
    reg(g, &pa).unwrap();
    out.push(q("gen", &|i| vb[i].clone(), &m, "bypass_raw_query_other_model", "managed"));
    out.push(ins(&db, "bypass_raw_insert_other_model", Some(vb[n - 1].clone())));
    db.close().unwrap(); drop(db);
    let db = Database::open(path).unwrap();
    db.embedding_providers().register_new(Arc::new(ps.clone())).unwrap();
    out.push(tq(&db, "restart_hidden_swap")); out.push(ins(&db, "restart_hidden_swap_insert", None));
    db.close().unwrap(); drop(db);
    let db = Database::open(path).unwrap();
    db.embedding_providers().register_new(Arc::new(pa.clone())).unwrap();
    out.push(tq(&db, "restart_same_model"));
    println!("{}", serde_json::to_string(&json!({"docs": docs, "cases": out})).unwrap().chars().map(|c| if c == '\u{2014}' || c == '\u{2013}' { '-' } else { c }).collect::<String>());
}

