use mongreldb_core::{index::hnsw::DenseHnsw, RowId};
use serde_json::json;
use std::time::Instant;
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let n: usize = args[2].parse().unwrap();
    let v: Vec<f32> = std::fs::read(&args[1]).unwrap().chunks_exact(4)
        .map(|a| f32::from_le_bytes(a.try_into().unwrap())).collect();
    let (m, efc) = (args[3].parse().unwrap(),args[4].parse().unwrap());
    let mut g = DenseHnsw::new(384,m,efc);
    let start=Instant::now();
    for (i,x) in v.chunks_exact(384).take(n).enumerate() {
        g.insert(x.to_vec(),RowId(i as u64));
    }
    let reachable:std::collections::HashSet<_> = g.reachable_from_entry(0).into_iter().map(|x|x.0 as usize).collect();
    let missing:Vec<_>=(0..n).filter(|i| !reachable.contains(i)).collect();
    let mut out=json!({"build_s":start.elapsed().as_secs_f64(),"reachable":reachable.len(),"unreachable":missing});
    let widths = if (m,efc)==(16,100) {vec![50,100,150,200,300,500,1000,n-1,n]} else {vec![100,200]};
    for ef in widths {
        let mut timings=vec![];
        let mut ids=vec![];
        for q in v.chunks_exact(384).skip(2*n) {
            let t=Instant::now();
            let hits=g.search_with_context(q,50,ef,None).unwrap();
            timings.push(t.elapsed().as_secs_f64()*1000.);
            ids.push(hits.iter().map(|h|h.0.0).collect::<Vec<_>>());
        }
        out[ef.to_string()]=json!({"ms":timings,"ids":ids});
    }
    println!("{out}");
}
