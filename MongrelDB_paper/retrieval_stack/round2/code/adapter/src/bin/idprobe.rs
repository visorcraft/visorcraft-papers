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


use mongreldb_core::query::{Condition, Fusion, NamedRetriever, Query, SearchRequest};
fn rec(out: &mut Vec<J>, group: &str, case: &str, expect_ok: bool, r: Result<usize>) {
    let (ok, kind, msg, n) = match r { Ok(n) => (true, "ok".to_string(), String::new(), n), Err(e) => {
        let s = format!("{e:?}"); let kind = s.split(|c| c=='(' || c==' ' || c=='{').next().unwrap().to_string(); (false, kind, e.to_string(), 0) } };
    out.push(json!({"group": group, "case": case, "expect_accept": expect_ok, "accepted": ok, "pass": ok==expect_ok, "kind": kind, "msg": msg, "n": n}));
}
fn ann(v: &Vec<f32>) -> Retriever { Retriever::Ann { column_id: 3, query: v.clone(), k: 10 } }
fn sreq(v: &Vec<f32>) -> SearchRequest { SearchRequest { must: vec![], retrievers: vec![NamedRetriever { name: "d".into(), weight: 1.0, retriever: ann(v) }], fusion: Fusion::ReciprocalRank { constant: 60 }, rerank: None, limit: 10, projection: None } }
fn cq(v: &Vec<f32>) -> Query { Query { conditions: vec![Condition::Ann { column_id: 3, query: v.clone(), k: 10 }], limit: None, offset: 0 } }
fn forged(v: Vec<f32>, sha: [u8;32], gen: u64) -> Value {
    let r = EmbeddingProviderRef { provider_id: "emb".into(), provider_version: "1".into(), model_id: "all-MiniLM-L6-v2".into(), model_version: "1".into(), model_artifact_sha256: sha, tokenizer_sha256: [0;32], preprocessing_sha256: [0;32], dimension: 384, normalization: EmbeddingNormalization::L2 };
    Value::GeneratedEmbedding(Box::new(GeneratedEmbeddingValue { vector: v, metadata: GeneratedEmbeddingMetadata { provider_id: "emb".into(), model_id: "all-MiniLM-L6-v2".into(), model_version: "1".into(), preprocessing_version: "raw-v1".into(), source_fingerprint: [0;32], status: EmbeddingGenerationStatus::Ready, last_error_category: None, attempt_count: 1, semantic_identity: r, provider_registry_generation: gen } }))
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
    db.set_history_retention_epochs(1000).ok();
    let mut o = vec![];
    let (q, w, fresh) = (vb[n].clone(), vb[n-1].clone(), t[n-1].clone());
    db.create_table("gen", schema(true)).unwrap();
    let e0 = put(&db, "gen", (0..300).map(|i| row(i, &t[i as usize], None)).collect()).unwrap();
    db.create_table("plain", schema(false)).unwrap();
    db.create_table("supplied", schema_src(Some(EmbeddingSource::SuppliedByApplication))).unwrap();
    for tb in ["plain", "supplied"] { put(&db, tb, (0..300).map(|i| row(i, &t[i as usize], Some(va[i as usize].clone()))).collect()).unwrap(); }
    put(&db, "gen", vec![row(300, &t[300], None)]).unwrap();
    for (tb, ok) in [("gen", false), ("plain", true), ("supplied", true)] {
        let g = if ok { "unmanaged" } else { "managed" };
        let nm = |c: &str| format!("{tb}:{c}");
        rec(&mut o, g, &nm("tx.put_batch raw"), ok, put(&db, tb, vec![row(9001, &fresh, Some(w.clone()))]).map(|_| 1));
        rec(&mut o, g, &nm("tx.put raw"), ok, { let mut tx = db.begin(); tx.put(tb, row(9002, &fresh, Some(w.clone()))).and_then(|_| tx.commit()).map(|_| 1) });
        rec(&mut o, g, &nm("tx update raw"), ok, { let h = db.table(tb).unwrap(); let rid = { let mut x = h.lock(); x.ensure_indexes_complete().unwrap(); x.lookup_pk(&Value::Int64(5).encode_key()).unwrap() };
            let mut tx = db.begin(); tx.update_many(tb, vec![(rid, row(5, &t[5], Some(w.clone())))]).and_then(|_| tx.commit()).map(|_| 1) });
        rec(&mut o, g, &nm("bulk_load raw"), ok, db.bulk_load(tb, vec![row(9003, &fresh, Some(w.clone()))]).map(|_| 1));
        rec(&mut o, g, &nm("Table.put raw"), ok, { let h = db.table(tb).unwrap(); let mut x = h.lock(); let r = x.put(row(9004, &fresh, Some(w.clone()))).map(|_| 1); if r.is_ok() { let _ = x.commit(); } r });
        let h = db.table(tb).unwrap();
        rec(&mut o, g, &nm("Table.retrieve"), ok, h.lock().retrieve(&ann(&q)).map(|v| v.len()));
        rec(&mut o, g, &nm("Table.retrieve_at historical"), ok, h.lock().retrieve_at(&ann(&q), Snapshot::at(if ok { db.visible_epoch() } else { e0 }), None).map(|v| v.len()));
        let snap = h.lock().snapshot();
        rec(&mut o, g, &nm("Table.retrieve on generation"), ok, h.lock().retrieve_at_with_candidate_authorization_on_generation(&ann(&q), snap, None, None).map(|v| v.len()));
        rec(&mut o, g, &nm("Table.search"), ok, h.lock().search(&sreq(&q)).map(|v| v.len()));
        rec(&mut o, g, &nm("Table.search on generation"), ok, h.lock().search_at_with_candidate_authorization_on_generation(&sreq(&q), snap, None, None).map(|v| v.len()));
        rec(&mut o, g, &nm("Database.search"), ok, db.search_for_current_principal(tb, &sreq(&q)).map(|v| v.len()));
        rec(&mut o, g, &nm("Table.query Condition::Ann"), ok, h.lock().query(&cq(&q)).map(|v| v.len()));
        rec(&mut o, g, &nm("Table.query_cached Condition::Ann"), ok, h.lock().query_cached(&cq(&q)).map(|v| v.len()));
        rec(&mut o, g, &nm("Database.query Condition::Ann"), ok, db.query_for_current_principal(tb, &cq(&q), None).map(|v| v.len()));
    }
    rec(&mut o, "managed_legit", "gen:retrieve_text", true, db.retrieve_text("gen", 3, &t[n], TextSearchOptions::new(10)).map(|r| r.hits.len()));
    rec(&mut o, "managed_legit", "gen:generated insert", true, put(&db, "gen", vec![row(9100, &fresh, None)]).map(|_| 1));
    // forged provenance: model B vector labelled as model A by the caller
    for (i, (lab, sha)) in [("forged GeneratedEmbedding matching labels, foreign sha", hex(j["shaB"].as_str().unwrap())), ("forged GeneratedEmbedding matching labels and sha", pa.sha)].iter().enumerate() {
        let mut r = row(9200 + i as i64, &fresh, None); r.push((3, forged(w.clone(), *sha, 1)));
        let res = put(&db, "gen", vec![r.clone()]);
        // if accepted, check whether the stored row is nearest to the B vector
        let stored_foreign = if res.is_ok() { let h = db.table("gen").unwrap(); let rid = h.lock().lookup_pk(&Value::Int64(9200 + i as i64).encode_key());
            db.retrieve_text("gen", 3, &fresh, TextSearchOptions::new(20)).map(|x| format!("{:?}", x.hits.iter().position(|hh| Some(hh.row_id)==rid))).unwrap_or_else(|e| e.to_string()) } else { String::new() };
        rec(&mut o, "forged_provenance", lab, false, res.map(|_| 1));
        o.last_mut().unwrap()["rank_of_new_row_for_fresh_text"] = json!(stored_foreign);
        let r2 = { let mut r = row(9300 + i as i64, &fresh, None); r.push((3, forged(w.clone(), *sha, 1))); let h = db.table("gen").unwrap(); let mut x = h.lock(); let rr = x.put(r).map(|_| 1); if rr.is_ok() { let _ = x.commit(); } rr };
        rec(&mut o, "forged_provenance", &format!("Table.put {lab}"), false, r2);
    }
    // declared (legacy) model sources
    for (tb, src) in [("configured", EmbeddingSource::ConfiguredModel { provider_id: "emb".into(), model_id: "all-MiniLM-L6-v2".into(), model_version: "1".into() }),
                      ("legacy_generated", EmbeddingSource::GeneratedColumn { provider: "emb".into() }),
                      ("local_model", EmbeddingSource::LocalModel { model_id: "emb".into(), model_path: Default::default() })] {
        if let Err(e) = db.create_table(tb, schema_src(Some(src))) { rec(&mut o, "declared_info", &format!("{tb}:create"), true, Err(e)); continue; }
        rec(&mut o, "declared", &format!("{tb}:tx.put raw"), false, put(&db, tb, vec![row(1, &fresh, Some(w.clone()))]).map(|_| 1));
        rec(&mut o, "declared", &format!("{tb}:bulk_load raw"), false, db.bulk_load(tb, vec![row(2, &fresh, Some(w.clone()))]).map(|_| 1));
        rec(&mut o, "declared", &format!("{tb}:retrieve"), false, db.table(tb).unwrap().lock().retrieve(&ann(&q)).map(|v| v.len()));
        rec(&mut o, "declared", &format!("{tb}:search"), false, db.table(tb).unwrap().lock().search(&sreq(&q)).map(|v| v.len()));
        rec(&mut o, "declared_info", &format!("{tb}:text-only insert"), true, put(&db, tb, vec![row(3, &fresh, None)]).map(|_| 1));
        rec(&mut o, "declared_info", &format!("{tb}:retrieve_text"), true, db.retrieve_text(tb, 3, &fresh, TextSearchOptions::new(10)).map(|r| r.hits.len()));
    }
    let _ = ids(&db, "plain", &[]); let _ = raw(&db, "plain", q.clone());
    println!("{}", serde_json::to_string(&o).unwrap());
}
