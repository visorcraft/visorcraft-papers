// Round 2 MongrelDB sidecar. Usage: mdb2 '<json config>'
use mongreldb_core::query::{
    encode_sparse_vector, AiExecutionContext, Condition, Fusion, NamedRetriever, Retriever,
    SearchRequest,
};
use mongreldb_core::schema::{
    AnnAlgorithm, AnnOptions, AnnQuantization, ColumnDef, ColumnFlags, IndexDef, IndexKind,
    IndexOptions, Schema, TypeId,
};
use mongreldb_core::{
    ColumnOperation, Database, Epoch, Permission, PolicyCommand, Principal, QueryTrace,
    ReadAuthorization, RowPolicy, SecurityCatalog, SecurityExpr, Value,
};
use serde_json::{json, Value as J};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::time::{Duration, Instant};

mod profile;
struct St {
    profile: Option<profile::Profile>,
    db: Database,
    vecs: Vec<f32>,
    sp: Vec<Vec<(u32, f32)>>,
    users: HashMap<String, Principal>,
    rls: bool,
    sparse: bool,
    text: Option<Vec<String>>,
    bm25: bool,
    n: usize,
}
fn col(id: u16, name: &str, ty: TypeId, pk: bool) -> ColumnDef {
    ColumnDef {
        id,
        name: name.into(),
        ty,
        flags: if pk {
            ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY)
        } else {
            ColumnFlags::empty()
        },
        default_value: None,
        embedding_source: None,
    }
}
fn idx(name: &str, c: u16, kind: IndexKind) -> IndexDef {
    IndexDef {
        name: name.into(),
        column_id: c,
        kind,
        predicate: None,
        options: Default::default(),
    }
}
fn b(s: &str) -> Value {
    Value::Bytes(s.as_bytes().to_vec())
}
type Res<T> = Result<T, String>;
fn es(e: mongreldb_core::MongrelError) -> String {
    format!("{e}")
}

impl St {
    fn v(&self, i: usize) -> Vec<f32> {
        self.vecs[i * 384..(i + 1) * 384].to_vec()
    }
    fn row(&self, r: &J) -> Vec<(u16, Value)> {
        let vi = r[2].as_u64().unwrap() as usize;
        let mut c = vec![
            (1, Value::Int64(r[0].as_i64().unwrap())),
            (2, Value::Int64(r[1].as_i64().unwrap())),
            (3, Value::Embedding(self.v(vi))),
            (4, b(r[3].as_str().unwrap())),
        ];
        if self.sparse {
            c.push((5, Value::Bytes(encode_sparse_vector(&self.sp[vi]).unwrap())));
        }
        if let Some(t) = &self.text {
            c.push((6, b(&t[vi])));
        }
        c
    }
    fn rid(&self, id: i64) -> Res<mongreldb_core::RowId> {
        let h = self.db.table("docs").map_err(es)?;
        let mut t = h.lock();
        t.ensure_indexes_complete().map_err(es)?;
        t.lookup_pk(&Value::Int64(id).encode_key())
            .ok_or(format!("missing pk {id}"))
    }
    fn handle(&self, q: &J) -> Res<J> {
        match q["op"].as_str().unwrap() {
            "load" => Ok(
                json!({"epoch": self.db.bulk_load("docs", q["rows"].as_array().unwrap().iter().map(|r| self.row(r)).collect()).map_err(es)?.0}),
            ),
            "write" => {
                let a = |k: &str| q[k].as_array().unwrap();
                let mut del = vec![];
                for d in a("del") {
                    del.push(self.rid(d.as_i64().unwrap())?);
                }
                let mut upd = vec![];
                for r in a("upd") {
                    upd.push((self.rid(r[0].as_i64().unwrap())?, self.row(r)));
                }
                let mut tx = self.db.begin();
                if !a("put").is_empty() {
                    tx.put_batch("docs", a("put").iter().map(|r| self.row(r)).collect())
                        .map_err(es)?;
                }
                if !upd.is_empty() {
                    tx.update_many("docs", upd).map_err(es)?;
                }
                if !del.is_empty() {
                    tx.delete_batch("docs", del).map_err(es)?;
                }
                Ok(json!({"epoch": tx.commit().map_err(es)?.0}))
            }
            "search" => {
                let vi = q["vec"].as_u64().unwrap() as usize;
                let k = q["k"].as_u64().unwrap() as usize;
                let ck = q["ck"].as_u64().map(|x| x as usize).unwrap_or(k);
                let leg = q["leg"].as_str().unwrap_or("dense");
                let acl = q["acl"].as_str();
                // GLUE_SEARCH_START
                let mut retrievers = vec![];
                if leg != "sparse" {
                    retrievers.push(NamedRetriever {
                        name: "d".into(),
                        weight: 1.0,
                        retriever: Retriever::Ann {
                            column_id: 3,
                            query: self.v(vi),
                            k: ck,
                        },
                    });
                }
                if leg != "dense" && self.bm25 {
                    let full = &self.text.as_ref().unwrap()[vi];
                    let query = if vi >= 2 * self.n {
                        full.clone()
                    } else {
                        // same query shaping sys2.qtok applies to document-as-query lookups in churn
                        let mut seen = vec![];
                        let low = full.to_lowercase();
                        for w in low.split(|c: char| {
                            !(c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
                        }) {
                            if w.len() > 3 && !seen.contains(&w.to_string()) {
                                seen.push(w.to_string());
                                if seen.len() == 12 {
                                    break;
                                }
                            }
                        }
                        seen.join(" ")
                    };
                    retrievers.push(NamedRetriever {
                        name: "s".into(),
                        weight: 1.0,
                        retriever: Retriever::Bm25 {
                            column_id: 6,
                            query,
                            k: ck,
                        },
                    });
                } else if leg != "dense" {
                    retrievers.push(NamedRetriever {
                        name: "s".into(),
                        weight: 1.0,
                        retriever: Retriever::Sparse {
                            column_id: 5,
                            query: self.sp[vi].clone(),
                            k: ck,
                        },
                    });
                }
                let must = acl
                    .map(|a| {
                        vec![Condition::BitmapEq {
                            column_id: 4,
                            value: b(a).encode_key(),
                        }]
                    })
                    .unwrap_or_default();
                let mut req = SearchRequest {
                    must,
                    retrievers,
                    fusion: Fusion::ReciprocalRank { constant: 60 },
                    rerank: None,
                    limit: k,
                    projection: Some(vec![1, 2, 4]),
                };
                if let Some(profile) = &self.profile {
                    profile.configure(&mut req, leg);
                }
                let ctx = match q["cap"].as_u64() {
                    Some(c) => AiExecutionContext::with_limits(
                        Duration::from_secs(60),
                        50_000_000,
                        c as usize,
                    ),
                    None => AiExecutionContext::with_timeout(Duration::from_secs(60), 50_000_000),
                };
                let p = if self.rls {
                    acl.map(|a| &self.users[a])
                } else {
                    None
                };
                let auth = ReadAuthorization {
                    operation: ColumnOperation::Select,
                    columns: vec![1, 2, 3, 4],
                    permissions: vec![],
                };
                // GLUE_SEARCH_END
                let run = || -> mongreldb_core::Result<Vec<mongreldb_core::query::SearchHit>> {
                    let pin = match q["at"].as_u64() {
                        Some(e) => Some(self.db.snapshot_at_owned(Epoch(e))?),
                        None => None,
                    };
                    if self.profile.is_some() {
                        if let Some((snapshot, _)) = pin.as_ref() {
                            return self.db.search_for_principal_at_snapshot_with_context(
                                "docs",
                                &req,
                                p,
                                Some(&ctx),
                                *snapshot,
                            );
                        }
                        return self.db.search_for_principal_with_context(
                            "docs",
                            &req,
                            p,
                            Some(&ctx),
                        );
                    }
                    self.db.with_authorized_scored_read_context_at(
                        "docs",
                        p,
                        p.is_some(),
                        Some(&auth),
                        Some(&ctx),
                        pin.as_ref().map(|x| x.0),
                        |t, s, ca, _| {
                            t.search_at_with_candidate_authorization_on_generation(
                                &req,
                                s,
                                ca,
                                Some(&ctx),
                            )
                        },
                    )
                };
                let t0 = Instant::now();
                let (res, tr) = if self.profile.is_some() || q["trace"].as_bool() == Some(true) {
                    let (r, t) = QueryTrace::capture(run);
                    (r, Some(t))
                } else {
                    (run(), None)
                };
                let hits = res.map_err(es)?;
                let us = t0.elapsed().as_micros() as u64;
                let out: Vec<J> = hits
                    .iter()
                    .map(|h| {
                        let g = |c: u16| {
                            h.cells
                                .iter()
                                .find(|x| x.0 == c)
                                .map(|x| match &x.1 {
                                    Value::Int64(i) => json!(i),
                                    Value::Bytes(s) => json!(String::from_utf8_lossy(s)),
                                    _ => J::Null,
                                })
                                .unwrap()
                        };
                        let legs: String = h
                            .components
                            .iter()
                            .map(|c| c.retriever_name.to_string())
                            .collect();
                        json!([g(1), g(2), g(4), legs])
                    })
                    .collect();
                let provider_ms = tr.as_ref().map_or(0., |t| t.provider_nanos as f64 / 1e6);
                let mut result = json!({"hits": out, "us": us, "trace": tr.filter(|_| q["trace"].as_bool() == Some(true)).map(|t| json!({"underfill_reason": t.underfill_reason, "cap_hit": t.candidate_cap_hit, "cap": t.candidate_cap, "final_hits": t.final_hits, "exact_gather": t.exact_vector_gather_nanos, "raw": t.raw_candidates}))});
                if self.profile.is_some() {
                    result["provider_ms"] = json!(provider_ms);
                    result["engine_ms"] = json!((us as f64 / 1e3 - provider_ms).max(0.));
                }
                Ok(result)
            }
            "checkpoint" => {
                self.db.checkpoint().map_err(es)?;
                Ok(json!({}))
            }
            "compact" => {
                let c = self.db.compact().map_err(es)?;
                self.db.gc().map_err(es)?;
                Ok(json!({"c": [c.0, c.1]}))
            }
            "quit" => {
                self.db.close().map_err(es)?;
                Ok(json!({}))
            }
            _ => Err("bad op".into()),
        }
    }
}

fn main() {
    let c: J = serde_json::from_str(&std::env::args().nth(1).unwrap()).unwrap();
    let s = |k: &str| c[k].as_str().unwrap_or("").to_string();
    let raw = std::fs::read(s("vec")).unwrap();
    let vecs: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let text: Option<Vec<String>> = if s("text").is_empty() {
        None
    } else {
        Some(serde_json::from_slice(&std::fs::read(s("text")).unwrap()).unwrap())
    };
    let bm25 = s("sparse") == "bm25";
    let n = c["n"].as_u64().unwrap_or(0) as usize;
    let sparse = !s("sparse").is_empty() && !bm25;
    let mut sp = vec![];
    if s("sparse") == "v1" {
        for t in text.as_ref().unwrap() {
            sp.push(mongreldb_core::index::sparse_terms_from_text_v1(
                t.as_bytes(),
                0,
            ));
        }
    } else if sparse {
        let r = std::fs::read(s("sparse")).unwrap();
        let u = |i: usize| u32::from_le_bytes([r[i], r[i + 1], r[i + 2], r[i + 3]]);
        let mut i = 0;
        while i < r.len() {
            let n = u(i) as usize;
            i += 4;
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push((u(i), f32::from_bits(u(i + 4))));
                i += 8;
            }
            sp.push(v);
        }
    }
    let rls = c["rls"].as_bool().unwrap_or(false);
    let path = s("path");
    let key = s("key");
    let reopen = c["reopen"].as_bool().unwrap_or(false);
    let t0 = Instant::now();
    let db = match (reopen, rls, key.is_empty()) {
        (false, true, _) => Database::create_with_credentials(&path, "admin", "bench-admin-pw"),
        (true, true, _) => Database::open_with_credentials(&path, "admin", "bench-admin-pw"),
        (false, false, true) => Database::create(&path),
        (true, false, true) => Database::open(&path),
        (false, false, false) => Database::create_with_key(&path, key.as_bytes()),
        (true, false, false) => Database::open_with_key(&path, key.as_bytes()),
    }
    .unwrap();
    let profile = c.get("profile").map(|_| profile::Profile::new(&c, &db));
    let open_us = t0.elapsed().as_micros() as u64;
    if !reopen {
        let mut cols = vec![
            col(1, "id", TypeId::Int64, true),
            col(2, "ver", TypeId::Int64, false),
            col(3, "embedding", TypeId::Embedding { dim: 384 }, false),
            col(4, "acl", TypeId::Bytes, false),
        ];
        let mut ann = idx("ann", 3, IndexKind::Ann);
        ann.options = IndexOptions {
            ann: Some(AnnOptions {
                m: 16,
                ef_construction: 100,
                ef_search: 100,
                quantization: AnnQuantization::Dense,
                algorithm: AnnAlgorithm::Hnsw,
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut ixs = vec![ann, idx("acl", 4, IndexKind::Bitmap)];
        if sparse {
            cols.push(col(5, "sparse", TypeId::Bytes, false));
            ixs.push(idx("sparse", 5, IndexKind::Sparse));
        }
        if text.is_some() {
            cols.push(col(6, "body", TypeId::Bytes, false));
        }
        if bm25 {
            ixs.push(idx("bm25", 6, IndexKind::Bm25));
        }
        if let Some(profile) = &profile {
            profile.schema(&mut cols, &mut ixs);
        }
        db.create_table(
            "docs",
            Schema {
                schema_id: 1,
                columns: cols,
                indexes: ixs,
                ..Schema::default()
            },
        )
        .unwrap();
        if let Some(h) = c["history"].as_u64() {
            db.set_history_retention_epochs(h).unwrap();
        }
        if rls {
            db.set_security_catalog(SecurityCatalog {
                rls_tables: vec!["docs".into()],
                policies: vec![RowPolicy {
                    name: "acl".into(),
                    table: "docs".into(),
                    command: PolicyCommand::Select,
                    subjects: vec!["public".into()],
                    permissive: true,
                    using: Some(SecurityExpr::ColumnEqCurrentUser { column: 4 }),
                    with_check: None,
                }],
                masks: vec![],
            })
            .unwrap();
            db.create_role("reader").unwrap();
            db.grant_permission(
                "reader",
                Permission::Select {
                    table: "docs".into(),
                },
            )
            .unwrap();
        }
    }
    let mut users = HashMap::new();
    if rls {
        for u in c["users"].as_array().unwrap() {
            let u = u.as_str().unwrap();
            if !reopen {
                db.create_user(u, "bench-user-pw").unwrap();
                db.grant_role(u, "reader").unwrap();
            }
            users.insert(u.to_string(), db.resolve_principal(u).unwrap());
        }
    }
    let st = Arc::new(St {
        profile,
        db,
        vecs,
        sp,
        users,
        rls,
        sparse,
        text,
        bm25,
        n,
    });
    let l = TcpListener::bind(format!("127.0.0.1:{}", c["port"])).unwrap();
    println!("READY {open_us}");
    std::io::stdout().flush().unwrap();
    for s in l.incoming() {
        let s = s.unwrap();
        s.set_nodelay(true).unwrap();
        let st = st.clone();
        std::thread::spawn(move || {
            let mut w = s.try_clone().unwrap();
            for line in BufReader::new(s).lines() {
                let Ok(line) = line else { break };
                let q: J = serde_json::from_str(&line).unwrap();
                let quit = q["op"] == "quit";
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| st.handle(&q)))
                    .unwrap_or(Err("panic".into()))
                    .unwrap_or_else(|e| json!({"err": e}));
                let mut o = serde_json::to_vec(&r).unwrap();
                o.push(b'\n');
                if w.write_all(&o).is_err() || quit {
                    if quit {
                        std::process::exit(0);
                    }
                    break;
                }
            }
        });
    }
}
