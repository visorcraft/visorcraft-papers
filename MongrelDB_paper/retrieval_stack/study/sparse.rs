use mongreldb_core::{index::sparse::SparseIndex, RowId};
use serde_json::json;
use std::{collections::HashMap, time::Instant};
type Terms = Vec<(u32,f32)>;
fn prune(v:&Terms, max:usize)->Terms {
    let mut kept=v.clone();
    if max!=0 && kept.len()>max {
        kept.sort_unstable_by(|a,b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        kept.truncate(max);
        kept.sort_unstable_by_key(|a|a.0);
    }
    kept
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let n:usize=args[2].parse().unwrap();
    let raw=std::fs::read(&args[1]).unwrap();
    let mut ints=raw.chunks_exact(4).map(|s|u32::from_le_bytes(s.try_into().unwrap()));
    let mut rows=vec![];
    while let Some(count)=ints.next() {
        let mut terms=vec![];
        for _ in 0..count {
            let t=ints.next().unwrap();
            let w=f32::from_bits(ints.next().unwrap());
            assert!(w.is_finite() && w>0.);
            terms.push((t,w));
        }
        assert!(terms.windows(2).all(|w|w[0].0<w[1].0));
        rows.push(terms);
    }
    for dc in [0,128,64,32] {
        let mut index=SparseIndex::new();
        let mut freq=HashMap::new();
        for (i,r) in rows.iter().take(n).enumerate() {
            let v=prune(r,dc);
            for (t,_) in &v {*freq.entry(*t).or_insert(0usize)+=1;}
            index.insert(&v,RowId(i as u64));
        }
        for qc in [0,32,16,8] {
            let mut lists=vec![];
            let mut times=vec![];
            let mut work=vec![];
            let mut qt=0;
            for r in &rows[2*n..] {
                let q=prune(r,qc);
                qt+=q.len();
                work.push(q.iter().map(|(t,_)|freq.get(t).copied().unwrap_or(0)).sum::<usize>());
                let start=Instant::now();
                let hits=index.try_search(&q,100).unwrap();
                times.push(start.elapsed().as_secs_f64()*1000.);
                lists.push(hits.into_iter().map(|(id,s)|(id.0,s)).collect::<Vec<_>>());
            }
            println!("{}",json!({"dc":dc,"qc":qc,"lists":lists,"ms":times,"postings":work,"dterms":freq.values().sum::<usize>(),"qterms":qt}));
        }
    }
}
