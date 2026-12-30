// BM25 correctness probes beyond the branch tests. usage: bm25probe <dir>
use mongreldb_core::query::{Condition, Fusion, NamedRetriever, Retriever, SearchRequest};
use mongreldb_core::schema::{ColumnDef, ColumnFlags, IndexDef, IndexKind, Schema, TypeId};
use mongreldb_core::*;
use serde_json::json;
use std::collections::HashMap;
fn col(id: u16, n: &str, ty: TypeId) -> ColumnDef { ColumnDef { id, name: n.into(), ty, flags: if id==1 { ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY) } else { ColumnFlags::empty() }, default_value: None, embedding_source: None } }
fn idx(c: u16, k: IndexKind) -> IndexDef { IndexDef { name: format!("i{c}"), column_id: c, kind: k, predicate: None, options: Default::default() } }
fn b(s: &str) -> Value { Value::Bytes(s.as_bytes().to_vec()) }
fn row(i: i64, g: &str, t: &str) -> Vec<(u16,Value)> { vec![(1,Value::Int64(i)),(2,b(g)),(3,b(t))] }
fn put(db:&Database, r: Vec<Vec<(u16,Value)>>) -> Epoch { let mut tx=db.begin(); tx.put_batch("d", r).unwrap(); tx.commit().unwrap() }
fn req(q:&str, g:Option<&str>, k:usize)->SearchRequest { SearchRequest { must: g.map(|g| vec![Condition::BitmapEq{column_id:2,value:b(g).encode_key()}]).unwrap_or_default(), retrievers: vec![NamedRetriever{name:"b".into(),weight:1.0,retriever:Retriever::Bm25{column_id:3,query:q.into(),k}}], fusion:Fusion::ReciprocalRank{constant:60}, rerank:None, limit:k, projection:Some(vec![1]) } }
fn ids(h:&[mongreldb_core::query::SearchHit])->Vec<i64>{ h.iter().map(|h| match &h.cells.iter().find(|c|c.0==1).unwrap().1 {Value::Int64(i)=>*i,_=>-1}).collect() }
fn find(db:&Database,q:&str,g:Option<&str>,k:usize)->Vec<i64>{ ids(&db.search_for_current_principal("d",&req(q,g,k)).unwrap()) }
fn rid(db:&Database,i:i64)->RowId{ let h=db.table("d").unwrap(); let mut t=h.lock(); t.ensure_indexes_complete().unwrap(); t.lookup_pk(&Value::Int64(i).encode_key()).unwrap() }
fn at(db:&Database,e:Epoch,q:&str,k:usize, m:&HashMap<RowId,i64>)->Vec<i64>{ let (s,_g)=db.snapshot_at_owned(e).unwrap(); db.table("d").unwrap().lock().retrieve_at(&Retriever::Bm25{column_id:3,query:q.into(),k},s,None).unwrap().iter().map(|h| *m.get(&h.row_id).unwrap_or(&-1)).collect() }
fn main(){
    let p=std::env::args().nth(1).unwrap(); let mut o=vec![];
    let mut c=|name:&str, got:Vec<i64>, want:Vec<i64>| { let (mut a,mut w)=(got.clone(),want.clone()); a.sort(); w.sort(); o.push(json!({"case":name,"pass":a==w,"got_n":got.len(),"want_n":want.len()})); };
    let db=Database::create(&p).unwrap();
    db.create_table("d",Schema{schema_id:1,columns:vec![col(1,"id",TypeId::Int64),col(2,"g",TypeId::Bytes),col(3,"t",TypeId::Bytes)],indexes:vec![idx(2,IndexKind::Bitmap),idx(3,IndexKind::Bm25)],..Schema::default()}).unwrap();
    db.set_history_retention_epochs(1000).unwrap();
    let mut rows=vec![];
    for i in 0..1000 { rows.push(row(i,"big","invoice ledger invoice ledger")); }
    for i in 1000..1020 { rows.push(row(i,"small","ledger about many other unrelated matters garden weather travel")); }
    rows.push(row(2000,"x","zephyr quokka")); rows.push(row(2001,"x","walrus narwhal"));
    db.bulk_load("d",rows).unwrap();
    c("exact term after bulk load", find(&db,"quokka",None,10), vec![2000]);
    c("filtered 2% scope returns all 10", find(&db,"ledger",Some("small"),10).into_iter().map(|_|1).collect(), vec![1;10]);
    c("unfiltered k=10", find(&db,"ledger",None,10).into_iter().map(|_|1).collect(), vec![1;10]);
    let r0=rid(&db,2000); let r1=rid(&db,2001); let m:HashMap<RowId,i64>=[(r0,2000),(r1,2001)].into_iter().collect();
    let e0=db.visible_epoch();
    let mut tx=db.begin(); tx.update_many("d",vec![(r0,row(2000,"x","completely different text"))]).unwrap(); tx.delete_batch("d",vec![r1]).unwrap(); tx.commit().unwrap();
    put(&db, vec![row(2002,"x","okapi")]);
    c("new insert visible", find(&db,"okapi",None,10), vec![2002]);
    c("updated-away term hidden", find(&db,"quokka",None,10), vec![]);
    c("deleted term hidden", find(&db,"narwhal",None,10), vec![]);
    c("historical: updated term", at(&db,e0,"quokka",10,&m), vec![2000]);
    c("historical: deleted term", at(&db,e0,"narwhal",10,&m), vec![2001]);
    // many rewrites of the top-scoring docs
    for i in 0..5 { let ups=(0..100).map(|j| (rid(&db,j), row(j,"big","invoice ledger invoice ledger invoice"))).collect(); let _=i; let mut tx=db.begin(); tx.update_many("d",ups).unwrap(); tx.commit().unwrap(); }
    c("k=10 after repeated updates of top docs", find(&db,"ledger",None,10).into_iter().map(|_|1).collect(), vec![1;10]);
    db.checkpoint().unwrap(); db.close().unwrap(); drop(db);
    let db=Database::open(&p).unwrap();
    c("after checkpoint+reopen", find(&db,"okapi",None,10), vec![2002]);
    c("historical after checkpoint+reopen: updated term", at(&db,e0,"quokka",10,&m), vec![2000]);
    db.compact().unwrap();
    c("after compact", find(&db,"okapi",None,10), vec![2002]);
    println!("{}", serde_json::to_string(&o).unwrap());
}