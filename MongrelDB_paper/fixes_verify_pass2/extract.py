
import json, csv, sys, os
import os as _os
R=sys.argv[1]; O=_os.path.join(_os.environ.get("MONGRELDB_BENCH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))), "round2/results/summary.json")
def c(n): return list(csv.DictReader(open(R+'/results/'+n)))
out={}
S=['mongreldb','pgvector','lancedb','qdrant','sqlitevec']
cv={r['system']:r for r in c('exp1_churn_violations.csv')}
bs={r['system']:r for r in c('exp1_by_system.csv')}
bl={(r['system'],r['level']):r for r in c('exp1_by_system_level.csv')}
sel={(r['system'],r['sel']):float(r['recall']) for r in c('exp1_by_system_sel.csv')}
ls={(r['system'],r['level'],r['sel']):float(r['p50_ms']) for r in c('exp1_by_system_level_sel.csv')}
tr=json.load(open(R+'/results/exp1b_transfer.json'))
e={}
for s in S:
  v=cv[s]; n=bl[(s,'none')]; h=bl[(s,'high')]
  e[s]=dict(q=float(bs[s]['queries']),cq=int(v['churn_queries']),flag=int(v['flagged_queries']),stale=int(v['stale'])+int(v['revoked']),unauth=int(v['unauth']),mixed=int(v['mixed']),short=int(v['underfill']),recall=float(bs[s]['recall']),sel=[sel[(s,x)] for x in ['50','10','1','0.1']],narrow=ls[(s,'none','0.1')],p50=float(n['p50_ms']),qps=float(n['qps']),cp50=float(h['p50_ms']),cp95=float(h['p95_ms']),cqps=float(h['qps']),w50=float(h['write_p50_ms']),leak=tr[s]['leaked_new_content'],tq=tr[s]['queries'])
out['e1']=e
out['rls']=dict(recall=float(bs['mongreldb_rlsonly']['recall']),narrow=ls[('mongreldb_rlsonly','none','0.1')],flag=int(cv['mongreldb_rlsonly']['flagged_queries']))
d=json.load(open(R+'/round2/results/summary.json')); o=json.load(open(O))
def pick(cat,s):
  return d.get(cat,{}).get(s) or o[cat][s]
out['sc']={s:pick('hybrid_scoped',s) for s in ['mongreldb','mongreldb_bm25','pgvector','lancedb','qdrant','sqlitevec_part']}
out['full']={ds:{s:{m:v['ndcg'] for m,v in (d['hybrid_full'].get(ds,{}).get(s) or o['hybrid_full'][ds][s]).items()} for s in ['mongreldb_bm25']+S} for ds in ['fiqa','scifact']}
out['fullp']={ds:d['hybrid_full'][ds]['mongreldb_bm25'] for ds in ['fiqa','scifact']}
out['churn']=d['churn']['mongreldb']; out['cf']=d['churn_fixed']
out['tt']={s:pick('timetravel',s) for s in ['mongreldb_rls']+S}
out['u']={s:[pick('underfill',s)[k] for k in ['_unexpected_short','_n','_explained','_short_total']]+[pick('underfill',s)['e2000']['recall']] for s in S}
en=d['encryption']; out['enc']=[en['enc']['p50']['markeralpha'],en['plain']['p50']['markeralpha'],sum(sum(1 for v in r.values() if v) for r in en['enc']['rejected']),sum(len(r) for r in en['enc']['rejected'])]
out['id']={k:[v['rejected'],v['trials'],v['ndcg']] for k,v in d['identity'].get('mongreldb',d['identity']).items()}
out['asof']=json.load(open(R+'/results/asof_sql_summary.json'))
out['bm']=json.load(open(R+'/results/bm25_probe.json'))
print(json.dumps(out))
