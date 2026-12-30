"""Isolate neighbor selection in a scratch copy. No engine files are written."""
from common import *
import subprocess
src=(ROOT/'src/crates/mongreldb-core/src/index/hnsw.rs').read_text()
def span(a,b):
    start=src.index(a)
    return src[start:src.index(b,start)]
body=span('struct VisitedSet','struct BinaryInsertScratch').split('#[derive(Default)]')[0]
body+=span('fn l2_norm','#[derive(serde::Deserialize)]\nstruct DenseHnswSerde')
body+=span('pub struct DenseHnsw','    #[cfg(test)]\n    fn assert_in_degree_exact')+'}\n'
body='\n'.join(l.split('//')[0] for l in body.splitlines() if '#[serde' not in l)
body=body.replace('crate::MongrelError','mongreldb_core::MongrelError')
body=body.replace('crate::query::work_units','units').replace('crate::query::FLOAT_WORK_QUANTUM','64')
driver=Path('graph.rs').read_text().replace('index::hnsw::DenseHnsw, ','')
driver=driver.replace('if (m,efc)==(16,100)','if false')
prelude='''#![allow(dead_code)]
use mongreldb_core::{query::AiExecutionContext,Result};
use std::{collections::{BinaryHeap,HashSet,HashMap},cmp::Reverse};
const MAX_HNSW_LEVEL:i32=32;
fn units(n:usize,q:usize)->usize {n.div_ceil(q).max(1)}
#[derive(Default)]
'''
test='''
            if self.diversify {
                let mut keep:Vec<(f32,usize)>=Vec::new();
                let mut deferred=vec![];
                for (d,i) in chosen {
                    if keep.iter().any(|&(_,j)| cosine_distance_with_norms(
                        &self.vectors[i],self.norms[i],&self.vectors[j],self.norms[j]) < d) {
                        deferred.push((d,i));
                    } else {
                        keep.push((d,i));
                        if keep.len()==m_layer {break;}
                    }
                }
                keep.extend(deferred.into_iter().take(m_layer-keep.len()));
                chosen=keep;
            }
            chosen.truncate(m_layer);'''
assert body.count('chosen.truncate(m_layer);')==1
body=body.replace('chosen.truncate(m_layer);',test).replace('pub struct DenseHnsw {','pub struct DenseHnsw {\n    diversify:bool,').replace('dim,\n            m,','diversify:false, dim,\n            m,')
driver=driver.replace('let start=Instant','g.diversify=args[5]=="diverse"; let start=Instant')
swap="""
                    if self.recip {
                        let list=&mut self.scratch.scored;
                        for pos in (1..list.len()).rev() {
                            let (distance,far)=list[pos];
                            if self.in_degree[far][layer]==1 && far!=node {continue;}
                            if list[..pos].iter().any(|&(_,near)| cosine_distance_with_norms(
                                &self.vectors[far],self.norms[far],&self.vectors[near],self.norms[near]) < distance) {
                                list[pos..].rotate_left(1);
                                break;
                            }
                        }
                    }
"""
body=body.replace('diversify:bool,','diversify:bool, recip:bool,').replace('diversify:false,','diversify:false, recip:false,')
body=body.replace('self.scratch.evicted.clear();',swap+'self.scratch.evicted.clear();')
driver=driver.replace('args[5]=="diverse";','matches!(args[5].as_str(),"diverse"|"both"); g.recip=matches!(args[5].as_str(),"recip"|"both");')
dest=HERE/'adapter/src/bin/diverse.rs'
dest.write_text(prelude+body+'\n'+driver)
env=dict(os.environ,CARGO_TARGET_DIR=str(ROOT/'cargo_target'),CARGO_NET_OFFLINE='true')
subprocess.run(['cargo','build','--release','--bin','diverse'],cwd='adapter',env=env,check=True)
for ds in sets:
    for how in ['control','diverse','recip','both']:
        p=Path(f'cache/{ds}.{how}.graph')
        if not p.exists():
            d=data(ds)
            g=json.loads(subprocess.check_output([ROOT/'cargo_target/release/diverse',f'{R2}/data/{ds}.f32',str(d['n']),'16','100',how]))
            if how=='control':
                ref=read(f'cache/{ds}.16.100.graph')
                assert all(ref[w]['ids']==g[w]['ids'] for w in ['100','200'])
            save(p,g)
            print(ds,how,g['reachable'],g['build_s'],np.mean([metrics(l,r)[0] for l,r in zip(g['100']['ids'],d['qrels'])]),flush=True)
