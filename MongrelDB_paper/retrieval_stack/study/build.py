"""Build an isolated instrumented copy of the benchmark adapter."""
from pathlib import Path
import os, subprocess, shutil
here=Path(__file__).resolve().parent
src=here.parent/'round2/code/adapter'
dst=here/'adapter'
(dst/'src').mkdir(parents=True,exist_ok=True)
(dst/'Cargo.toml').write_text((src/'Cargo.toml').read_text().split('[[bin]]')[0].replace('../../../src','../../src').replace('mdb2','study_adapter')+'[workspace]\n')
shutil.copyfile(src/'Cargo.lock',dst/'Cargo.lock')
s=(src/'src/main.rs').read_text()
def change(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
change('json!([g(1), g(2), g(4), legs])','''{
                        use mongreldb_core::query::RetrieverScore::*;
                        let scores: Vec<_> = h.components.iter().map(|c| {
                            let score = match c.raw_score {
                                AnnCosineDistance(x) => 1.0 - f64::from(x),
                                SparseDotProduct(x) | Bm25(x) => x,
                                _ => unreachable!()
                            };
                            json!([c.retriever_name.as_ref(), c.rank, score])
                        }).collect();
                        json!([g(1), g(2), g(4), legs, scores, h.fused_score])
                    }''')
change('let bm25 = s("sparse") == "bm25";','let bm25 = s("sparse") == "bm25" || c["triple"] == true;')
change('&& !bm25;', '&& s("sparse") != "bm25";')
change('} else if leg != "dense" {','} if leg == "triple" || leg == "learned" || (leg != "dense" && !self.bm25) {')
change('if leg != "sparse" {','if leg != "sparse" && leg != "learned" {')
change('if leg != "dense" && self.bm25 {','if leg != "dense" && leg != "learned" && self.bm25 {')
change('name: "s".into(), weight: 1.0, retriever: Retriever::Sparse','name: "l".into(), weight: 1.0, retriever: Retriever::Sparse')
change('columns: vec![1, 2, 3, 4]', 'columns: (1..=6).filter(|i| (*i != 5 || self.sparse) && (*i != 6 || self.text.is_some())).collect()')
change('let bm25 =','''if let Some(p) = c["tokens"].as_str() {
        use mongreldb_core::index::analyzer::analyze_text;
        let a: Vec<_> = text.as_ref().unwrap().iter().map(|t| analyze_text(t,&Default::default())).collect();
        std::fs::write(p, serde_json::to_vec(&a).unwrap()).unwrap();
    }
    let bm25 =''')
change('constant: 60','constant: q["constant"].as_u64().unwrap_or(60) as u32')
s+='\n'+(here/'timing.rs').read_text()
change('struct St { db:', 'struct St { stats: Stats, db:')
change('let st = Arc::new(St { db,','''let stats=if c["stats"]==true { stats(&text.as_ref().unwrap()[..n]) } else { Stats::default() };
    let st = Arc::new(St { stats, db,''')
change('let leg = q["leg"]','''let warm=q["leg"].as_str().unwrap_or("").starts_with("warm_");
                let mode=q["leg"].as_str().unwrap_or("").trim_start_matches("warm_");
                let leg = match mode { "lex"=>"sparse","stack"=>"triple",_=>q["leg"]''')
change('unwrap_or("dense");','unwrap_or("dense") };')
change('limit: k, projection: Some(vec![1, 2, 4])','''limit: match mode { "lex"=>ck,"stack"=>ck*3,_=>k }, projection: Some(if warm {vec![1,2,4]} else {match mode { "lex"=>vec![1,2,4,6],"stack"=>vec![1,2,3,4,5,6],_=>vec![1,2,4] }})''')
change('let hits = res.map_err(es)?;', '''let mut hits = res.map_err(es)?;
                if matches!(mode,"lex"|"stack") && !hits.is_empty() {
                    if mode=="lex" { lexical(&mut hits,&self.text.as_ref().unwrap()[vi],if warm {self.text.as_deref()} else {None}); }
                    else { complete(&mut hits,self,vi,warm); }
                    hits.sort_by(|a,b|b.final_score.total_cmp(&a.final_score).then(a.row_id.cmp(&b.row_id)));
                    hits.truncate(k);
                }''')
change('let mut retrievers = vec![];', '''let live:Option<Vec<(u32,f32)>>=q.get("terms").map(|v|serde_json::from_value(v.clone()).unwrap());
                let sparse_query=live.as_deref().or_else(||self.sp.get(vi).map(Vec::as_slice)).unwrap_or_default();
                let mut retrievers = vec![];''')
change('query: self.sp[vi].clone()', 'query: sparse_query.to_vec()')
change('complete(&mut hits,self,vi,warm)', 'complete(&mut hits,self,vi,warm,sparse_query)')
change('legs, scores, h.fused_score', 'legs, scores, h.final_score')
(dst/'src/main.rs').write_text(s)
subprocess.run(['cargo','build','--release'],cwd=dst,env=dict(os.environ,CARGO_TARGET_DIR=str(here.parent/'cargo_target'),CARGO_NET_OFFLINE='true'),check=True)
