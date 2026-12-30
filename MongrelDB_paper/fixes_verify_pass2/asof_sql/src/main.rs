
// SQL AS OF EPOCH latency and exactness probe. usage: asof_sql <dbpath> <nqueries>
use mongreldb_core::schema::{AnnAlgorithm, AnnOptions, AnnQuantization, ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions, Schema, TypeId};
use mongreldb_core::*;
use mongreldb_query::MongrelSession;
use serde_json::{json, Value as J};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Instant;
type R = (i64, i64, usize, String);
fn col(id: u16, name: &str, ty: TypeId, pk: bool) -> ColumnDef { ColumnDef { id, name: name.into(), ty, flags: if pk { ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY) } else { ColumnFlags::empty() }, default_value: None, embedding_source: None } }
fn idx(name: &str, c: u16, kind: IndexKind) -> IndexDef { IndexDef { name: name.into(), column_id: c, kind, predicate: None, options: Default::default() } }
struct L(u64); impl L { fn n(&mut self, m: usize) -> usize { self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((self.0 >> 33) as usize) % m } }
async fn run(s: &MongrelSession, sql: &str) -> std::result::Result<Vec<Vec<i64>>, String> {
    let b = s.run(sql).await.map_err(|e| e.to_string())?;
    let mut o = vec![];
    for b in b { for r in 0..b.num_rows() { o.push(b.columns().iter().map(|c| c.as_any().downcast_ref::<arrow::array::Int64Array>().unwrap().value(r)).collect()); } }
    Ok(o)
}
#[tokio::main]
async fn main() {
    let a: Vec<String> = std::env::args().collect(); let path = &a[1]; let nq: usize = a[2].parse().unwrap(); let rls = a.get(3).map(|s| s=="rls").unwrap_or(false);
    let raw = std::fs::read(format!("{}/round2/data/scifact.f32", std::env::var("MONGRELDB_BENCH_ROOT").unwrap_or_else(|_| ".".into()))).unwrap();
    let vf: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();
    let v = |i: usize| vf[i*384..(i+1)*384].to_vec();
    let n = (vf.len()/384 - 300)/2;
    let row = |r: &R| vec![(1, Value::Int64(r.0)), (2, Value::Int64(r.1)), (3, Value::Embedding(v(r.2))), (4, Value::Bytes(r.3.as_bytes().to_vec()))];
    let open = |re: bool| if rls { if re { Database::open_with_credentials(path, "admin", "bench-admin-pw") } else { Database::create_with_credentials(path, "admin", "bench-admin-pw") } } else if re { Database::open(path) } else { Database::create(path) }.unwrap();
    let db = open(false);
    let mut ann = idx("ann", 3, IndexKind::Ann);
    ann.options = IndexOptions { ann: Some(AnnOptions { m: 16, ef_construction: 100, ef_search: 100, quantization: AnnQuantization::Dense, algorithm: AnnAlgorithm::Hnsw, ..Default::default() }), ..Default::default() };
    db.create_table("docs", Schema { schema_id: 1, columns: vec![col(1,"id",TypeId::Int64,true), col(2,"ver",TypeId::Int64,false), col(3,"embedding",TypeId::Embedding{dim:384},false), col(4,"acl",TypeId::Bytes,false)], indexes: vec![ann, idx("acl",4,IndexKind::Bitmap)], ..Schema::default() }).unwrap();
    db.set_history_retention_epochs(1000).unwrap();
    let t: Vec<String> = (0..10).map(|i| format!("t{i}")).collect();
    if rls {
        db.set_security_catalog(SecurityCatalog { rls_tables: vec!["docs".into()], policies: vec![RowPolicy { name: "acl".into(), table: "docs".into(), command: PolicyCommand::Select, subjects: vec!["public".into()], permissive: true, using: Some(SecurityExpr::ColumnEqCurrentUser { column: 4 }), with_check: None }], masks: vec![] }).unwrap();
        db.create_role("reader").unwrap(); db.grant_permission("reader", Permission::Select { table: "docs".into() }).unwrap();
        for u in &t { db.create_user(u, "bench-user-pw").unwrap(); db.grant_role(u, "reader").unwrap(); }
    }
    let mut st: BTreeMap<i64, R> = (0..n).map(|i| (i as i64, (i as i64, 0, i, if i%100<10 { t[i%100].clone() } else { "bg".into() }))).collect();
    let mut ep = vec![db.bulk_load("docs", st.values().map(row).collect()).unwrap().0];
    let mut hist = vec![st.clone()];
    let mut g = L(7);
    for c in 1..=100i64 {
        let ten: Vec<i64> = st.values().filter(|r| r.3!="bg").map(|r| r.0).collect(); let bg: Vec<i64> = st.values().filter(|r| r.3=="bg").map(|r| r.0).collect();
        let mut pick = BTreeSet::new(); while pick.len()<12 { pick.insert(ten[g.n(ten.len())]); }
        let pick: Vec<i64> = pick.into_iter().collect(); let mut upd = vec![];
        for &i in &pick[0..3] { let r=&st[&i]; upd.push((i,c,(r.2+n)%(2*n),r.3.clone())); }
        for &i in &pick[3..6] { let r=&st[&i]; let o = if c%2==1 { let k=g.n(10); if t[k]==r.3 {"bg".to_string()} else {t[k].clone()} } else {"bg".into()}; upd.push((i,c,r.2,o)); }
        let mut mv = BTreeSet::new(); while mv.len()<3 { mv.insert(bg[g.n(bg.len())]); }
        for (j,&i) in mv.iter().enumerate() { upd.push((i,c,st[&i].2,st[&pick[6+j]].3.clone())); }
        let dels = pick[6..9].to_vec();
        let rid = |i: i64| { let h=db.table("docs").unwrap(); let mut x=h.lock(); x.ensure_indexes_complete().unwrap(); x.lookup_pk(&Value::Int64(i).encode_key()).unwrap() };
        let mut tx = db.begin();
        tx.update_many("docs", upd.iter().map(|r| (rid(r.0), row(r))).collect()).unwrap();
        tx.delete_batch("docs", dels.iter().map(|&i| rid(i)).collect()).unwrap();
        ep.push(tx.commit().unwrap().0);
        for i in dels { st.remove(&i); } for r in upd { st.insert(r.0, r); } hist.push(st.clone());
    }
    db.checkpoint().unwrap(); db.close().unwrap(); drop(db);
    let db = Arc::new(open(true));
    let mut ses: BTreeMap<String, MongrelSession> = BTreeMap::new();
    let main = MongrelSession::open(db.clone()).unwrap();
    if rls { for u in &t { ses.insert(u.clone(), MongrelSession::open_as(db.clone(), db.resolve_principal(u).unwrap()).unwrap()); } }
    let mut out: BTreeMap<&str, Vec<J>> = BTreeMap::new();
    for q in 0..nq+5 {
        let c = g.n(100); let u = t[g.n(10)].clone(); let qi = 2*n + g.n(300); let e = ep[c];
        let mine: BTreeSet<(i64,i64)> = hist[c].values().filter(|r| r.3==u).map(|r| (r.0,r.1)).collect();
        let ids: Vec<i64> = mine.iter().map(|x| x.0).collect(); let one = ids[g.n(ids.len())];
        let lo = g.n(n-200) as i64;
        let rng: BTreeSet<(i64,i64)> = hist[c].values().filter(|r| r.0>=lo && r.0<lo+200 && (!rls || r.3==u)).map(|r| (r.0,r.1)).collect();
        let s = if rls { &ses[&u] } else { &main };
        let qs = format!("[{}]", v(qi).iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
        let qv = v(qi);
        let mut sc: Vec<(f32,(i64,i64))> = hist[c].values().filter(|r| r.3==u).map(|r| (v(r.2).iter().zip(&qv).map(|(a,b)| a*b).sum(), (r.0,r.1))).collect();
        sc.sort_by(|a,b| b.0.total_cmp(&a.0)); let top: BTreeSet<_> = sc.iter().take(10).map(|x| x.1).collect();
        let cases: Vec<(&str,String,BTreeSet<(i64,i64)>,bool)> = vec![
            ("filter_eq", format!("SELECT id, ver FROM docs AS OF EPOCH {e} WHERE acl = '{u}'"), mine.clone(), false),
            ("pk", format!("SELECT id, ver FROM docs AS OF EPOCH {e} WHERE id = {one}"), mine.iter().filter(|x| x.0==one).cloned().collect(), false),
            ("range", format!("SELECT id, ver FROM docs AS OF EPOCH {e} WHERE id >= {lo} AND id < {}", lo+200), rng, false),
            ("count_filter", format!("SELECT COUNT(*) FROM docs AS OF EPOCH {e} WHERE acl = '{u}'"), [(mine.len() as i64,0)].into_iter().collect(), false),
            ("ann_filtered", format!("SELECT id, ver FROM docs AS OF EPOCH {e} WHERE acl = '{u}' AND ann_search(embedding, '{qs}', 10)"), top, true),
        ];
        for (k, sql, want, isann) in cases {
            let t0 = Instant::now(); let r = run(s, &sql).await; let ms = t0.elapsed().as_secs_f64()*1e3;
            if q<5 { continue; }
            let valid = if isann { &mine } else { &want };
            out.entry(k).or_default().push(match r { Err(err) => json!({"ms":ms,"err":err.chars().take(200).collect::<String>()}), Ok(rows) => {
                let got: BTreeSet<(i64,i64)> = rows.iter().map(|r| (r[0], *r.get(1).unwrap_or(&0))).collect();
                json!({"ms":ms,"n":got.len(),"wrong":got.difference(valid).count(),"missing": if isann {10usize.saturating_sub(got.len())} else {want.difference(&got).count()},"exact":got==want,"recall": got.intersection(&want).count() as f64/want.len().max(1) as f64}) }});
        }
    }
    println!("{}", serde_json::to_string(&out).unwrap());
}