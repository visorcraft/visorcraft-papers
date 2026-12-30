// Thin JSON-lines sidecar exposing mongreldb-core to the Python harness.
// Usage: mdb_adapter <db_dir> <vectors.f32> <dim> <port> <ef_search> <ef_construction> <users comma list> [mode]
use mongreldb_core::query::{AiExecutionContext, Condition, Fusion, NamedRetriever, Retriever, RetrieverScore, SearchRequest};
use mongreldb_core::schema::{AnnAlgorithm, AnnOptions, AnnQuantization, ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions, Schema, TypeId};
use mongreldb_core::{ColumnOperation, Database, Permission, PolicyCommand, Principal, ReadAuthorization, RowPolicy, SecurityCatalog, SecurityExpr, Value};
use serde_json::{json, Value as J};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::time::{Duration, Instant};

struct St { db: Database, vecs: Vec<f32>, dim: usize, users: HashMap<String, Principal>, bound: bool, rls: bool, both: bool }

fn col(id: u16, name: &str, ty: TypeId, pk: bool) -> ColumnDef {
    ColumnDef { id, name: name.into(), ty, flags: if pk { ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY) } else { ColumnFlags::empty() }, default_value: None, embedding_source: None }
}
fn bidx(name: &str, c: u16) -> IndexDef { IndexDef { name: name.into(), column_id: c, kind: IndexKind::Bitmap, predicate: None, options: Default::default() } }

impl St {
    fn v(&self, i: usize) -> Vec<f32> { self.vecs[i*self.dim..(i+1)*self.dim].to_vec() }
    // row: [id, ver, vec, acl, attr]
    fn row(&self, r: &J) -> Vec<(u16, Value)> {
        let a = r.as_array().unwrap();
        vec![(1, Value::Int64(a[0].as_i64().unwrap())), (2, Value::Int64(a[1].as_i64().unwrap())),
             (3, Value::Embedding(self.v(a[2].as_u64().unwrap() as usize))),
             (4, Value::Bytes(a[3].as_str().unwrap().as_bytes().to_vec())),
             (5, Value::Bytes(a[4].as_str().unwrap().as_bytes().to_vec()))]
    }
    fn rid(&self, id: i64) -> Result<mongreldb_core::RowId, String> {
        let h = self.db.table("docs").map_err(|e| e.to_string())?;
        let mut t = h.lock();
        t.ensure_indexes_complete().map_err(|e| e.to_string())?;
        t.lookup_pk(&Value::Int64(id).encode_key()).ok_or(format!("missing pk {id}"))
    }
    fn handle(&self, q: &J) -> Result<J, String> {
        let es = |e: mongreldb_core::MongrelError| format!("{e:?}");
        match q["op"].as_str().unwrap() {
            "load" => {
                let rows: Vec<_> = q["rows"].as_array().unwrap().iter().map(|r| self.row(r)).collect();
                let e = self.db.bulk_load("docs", rows).map_err(es)?;
                Ok(json!({"epoch": e.0}))
            }
            "write" => {
                let puts = q["put"].as_array().cloned().unwrap_or_default();
                let ups = q["upd"].as_array().cloned().unwrap_or_default();
                let dels = q["del"].as_array().cloned().unwrap_or_default();
                let t0 = Instant::now();
                let mut del_ids = vec![]; for d in &dels { del_ids.push(self.rid(d.as_i64().unwrap())?); }
                let mut upd = vec![]; for r in &ups { let id = r[0].as_i64().unwrap(); upd.push((self.rid(id)?, self.row(r))); }
                let mut tx = self.db.begin();
                if !puts.is_empty() { tx.put_batch("docs", puts.iter().map(|r| self.row(r)).collect()).map_err(es)?; }
                if !upd.is_empty() { tx.update_many("docs", upd).map_err(es)?; }
                if !del_ids.is_empty() { tx.delete_batch("docs", del_ids).map_err(es)?; }
                let e = tx.commit().map_err(es)?;
                Ok(json!({"epoch": e.0, "us": t0.elapsed().as_micros() as u64}))
            }
            "search" => {
                let acl = q["acl"].as_str().unwrap();
                let k = q["k"].as_u64().unwrap() as usize;
                let mut must = vec![];
                if !self.rls || self.both { must.push(Condition::BitmapEq { column_id: 4, value: Value::Bytes(acl.as_bytes().to_vec()).encode_key() }); }
                if let Some(a) = q["attr"].as_str() { must.push(Condition::BitmapEq { column_id: 5, value: Value::Bytes(a.as_bytes().to_vec()).encode_key() }); }
                let req = SearchRequest { must, retrievers: vec![NamedRetriever { name: "ann".into(), weight: 1.0,
                    retriever: Retriever::Ann { column_id: 3, query: self.v(q["vec"].as_u64().unwrap() as usize), k } }],
                    fusion: Fusion::ReciprocalRank { constant: 60 }, rerank: None, limit: k, projection: Some(vec![1, 2, 4]) };
                let p = if self.rls { Some(self.users.get(acl).ok_or("no user")?) } else { None };
                let auth = ReadAuthorization { operation: ColumnOperation::Select, columns: vec![1, 2, 3, 4, 5], permissions: vec![] };
                let ctx = AiExecutionContext::with_timeout(Duration::from_secs(60), 50_000_000);
                let t0 = Instant::now();
                let (hits, stamp) = self.db.with_authorized_scored_read_context_at_stamped("docs", p, self.bound && self.rls, Some(&auth), Some(&ctx), None,
                    |t, s, ca, _| t.search_at_with_candidate_authorization_on_generation(&req, s, ca, Some(&ctx))).map_err(es)?;
                let us = t0.elapsed().as_micros() as u64;
                let out: Vec<J> = hits.iter().map(|h| {
                    let g = |c: u16| h.cells.iter().find(|x| x.0 == c).map(|x| if let Value::Int64(i) = x.1 { i } else { -1 }).unwrap_or(-1);
                    let d = match h.components.first().map(|c| &c.raw_score) { Some(RetrieverScore::AnnCosineDistance(d)) => *d as f64, _ => -1.0 };
                    let o = h.cells.iter().find(|x| x.0 == 4).map(|x| if let Value::Bytes(b) = &x.1 { String::from_utf8_lossy(b).into_owned() } else { String::new() }).unwrap_or_default();
                    json!([g(1), g(2), d, o])
                }).collect();
                Ok(json!({"hits": out, "epoch": stamp.snapshot.epoch.0, "us": us}))
            }
            "quit" => std::process::exit(0),
            _ => Err("bad op".into()),
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dim: usize = a[3].parse().unwrap();
    let raw = std::fs::read(&a[2]).unwrap();
    let vecs: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let efs: usize = a[5].parse().unwrap(); let efc: usize = a[6].parse().unwrap();
    let mode = a.get(8).map(|s| s.as_str()).unwrap_or("auth");
    let bound = mode == "auth" || mode == "both"; let rls = mode != "filter"; let both = mode == "both";
    let db = if bound { Database::create_with_credentials(&a[1], "admin", "bench-admin-pw").unwrap() } else { Database::create(&a[1]).unwrap() };
    db.create_table("docs", Schema { schema_id: 1, columns: vec![col(1,"id",TypeId::Int64,true), col(2,"ver",TypeId::Int64,false),
        col(3,"embedding",TypeId::Embedding{dim: dim as u32},false), col(4,"acl",TypeId::Bytes,false), col(5,"attr",TypeId::Bytes,false)],
        indexes: vec![IndexDef { name: "ann".into(), column_id: 3, kind: IndexKind::Ann, predicate: None, options: IndexOptions { ann: Some(AnnOptions {
            m: 16, ef_construction: efc, ef_search: efs, quantization: AnnQuantization::Dense, algorithm: AnnAlgorithm::Hnsw, ..AnnOptions::default() }), ..IndexOptions::default() } },
            bidx("acl", 4), bidx("attr", 5)], ..Schema::default() }).unwrap();
    let mut users = HashMap::new();
    if rls {
        db.set_security_catalog(SecurityCatalog { rls_tables: vec!["docs".into()], policies: vec![RowPolicy { name: "acl".into(), table: "docs".into(),
            command: PolicyCommand::Select, subjects: vec!["public".into()], permissive: true, using: Some(SecurityExpr::ColumnEqCurrentUser { column: 4 }), with_check: None }], masks: vec![] }).unwrap();
        if bound { db.create_role("reader").unwrap(); db.grant_permission("reader", Permission::Select { table: "docs".into() }).unwrap(); }
        for u in a[7].split(',') {
            let p = if bound { db.create_user(u, "bench-user-pw").unwrap(); db.grant_role(u, "reader").unwrap(); db.resolve_principal(u).unwrap() }
            else { Principal { user_id: 0, created_epoch: 0, username: u.into(), is_admin: false, roles: vec![], permissions: vec![Permission::Select { table: "docs".into() }] } };
            users.insert(u.to_string(), p);
        }
    }
    let st = Arc::new(St { db, vecs, dim, users, bound, rls, both });
    let l = TcpListener::bind(format!("127.0.0.1:{}", a[4])).unwrap();
    println!("READY"); std::io::stdout().flush().unwrap();
    for s in l.incoming() {
        let s = s.unwrap(); s.set_nodelay(true).unwrap(); let st = st.clone();
        std::thread::spawn(move || {
            let mut w = s.try_clone().unwrap();
            for line in BufReader::new(s).lines() {
                let Ok(line) = line else { break };
                let q: J = serde_json::from_str(&line).unwrap();
                let r = st.handle(&q).unwrap_or_else(|e| json!({"err": e}));
                let mut b = serde_json::to_vec(&r).unwrap(); b.push(b'\n');
                if w.write_all(&b).is_err() { break; }
            }
        });
    }
}
