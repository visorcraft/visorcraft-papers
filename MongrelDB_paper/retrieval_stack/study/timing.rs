use mongreldb_core::index::{analyzer::analyze_text, bm25::{bm25_idf,bm25_term_score}};
use mongreldb_core::query::{SearchHit,RetrieverScore};
use std::collections::HashSet;
#[derive(Default)]
struct Stats {
    forward: Vec<HashMap<String,f64>>,
    df: HashMap<String,u32>,
    avg: f64,
    count: f64,
}
fn terms(s:&str)->Vec<String> {
    analyze_text(s,&Default::default())
}
fn stats(text:&[String])->Stats {
    let mut a=Stats::default();
    for doc in text {
        let v=terms(doc);
        if v.is_empty() {continue;}
        a.count+=1.;
        a.avg+=v.len() as f64;
        for word in v.into_iter().collect::<HashSet<_>>() {
            *a.df.entry(word).or_default()+=1;
        }
    }
    a.avg/=a.count;
    for doc in text {
        let ts=terms(doc);
        let dl=ts.len() as f64;
        let mut contributions=HashMap::new();
        for t in ts { *contributions.entry(t).or_insert(0.)+=1.; }
        for (t,v) in &mut contributions {
            *v=bm25_term_score(*v,dl,a.avg,bm25_idf(a.count,a.df[t] as f64),1.2f32 as f64,0.75);
        }
        a.forward.push(contributions);
    }
    a
}
fn bytes(h:&SearchHit,col:u16)->&[u8] {
    match &h.cells.iter().find(|x|x.0==col).unwrap().1 { Value::Bytes(v)=>v,_=>unreachable!() }
}
fn pk(h:&SearchHit)->usize {
    match &h.cells.iter().find(|x|x.0==1).unwrap().1 {Value::Int64(x)=>*x as usize,_=>unreachable!()}
}
fn lexical(hits:&mut [SearchHit],query:&str,warm:Option<&[String]>) {
    let a=terms(query);
    let pairs=a.windows(2).collect::<HashSet<_>>();
    let mut best=0.;
    for h in hits {
        let RetrieverScore::Bm25(s)=h.components[0].raw_score else {unreachable!()};
        if best==0. {best=s;}
        let mut remain=pairs.clone();
        if !pairs.is_empty() {
            let b=terms(if let Some(text)=warm { &text[pk(h)] } else {std::str::from_utf8(bytes(h,6)).unwrap()});
            for p in b.windows(2) { remain.remove(p); }
        }
        h.final_score=s/best+0.3*(pairs.len()-remain.len()) as f64/pairs.len().max(1) as f64;
    }
}
fn cosine(a:&[f32],b:&[f32])->f64 {
    let (mut dot,mut x,mut y)=(0.,0.,0.);
    for (&u,&v) in a.iter().zip(b) {
        let (u,v)=(u as f64,v as f64);
        dot+=u*v; x+=u*u; y+=v*v;
    }
    1.-f64::from((1.-dot/(x*y).sqrt()) as f32)
}
fn decode_dot(q:&[(u32,f32)],raw:&[u8])->f64 {
    assert_eq!(u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize*8+8,raw.len());
    let mut s=0.;
    let mut i=0;
    for t in raw[8..].chunks_exact(8) {
        let term=u32::from_le_bytes(t[..4].try_into().unwrap());
        while i<q.len() && q[i].0<term {i+=1;}
        if i==q.len(){break;}
        if term==q[i].0 {
            s+=f64::from(q[i].1)*f64::from(f32::from_le_bytes(t[4..].try_into().unwrap()));
        }
    }
    s
}
fn complete(hits:&mut [SearchHit],st:&St,vi:usize,warm:bool,sparse_query:&[(u32,f32)]) {
    let dense=st.v(vi);
    let stats=&st.stats;
    let mut q=terms(&st.text.as_ref().unwrap()[vi]);
    let mut seen=HashSet::new();
    q.retain(|w|seen.insert(w.clone()));
    let mut tf:HashMap<&str,(f64,u32)>=q.iter().map(|t|{
        (t.as_str(),(bm25_idf(stats.count,*stats.df.get(t).unwrap_or(&0) as f64),0))
    }).collect();
    let mut values=Vec::new();
    hits.sort_by_key(|h|h.row_id);
    for h in hits.iter() {
        let mut val=[None;3];
        for c in &h.components {
            match c.raw_score {
                RetrieverScore::AnnCosineDistance(x)=>val[0]=Some(1.-x as f64),
                RetrieverScore::Bm25(x)=>val[1]=Some(x),
                RetrieverScore::SparseDotProduct(x)=>val[2]=Some(x),
                _=>unreachable!()
            }
        }
        let x=val[0].unwrap_or_else(||{
            if warm { return cosine(&dense,&st.vecs[pk(h)*384..(pk(h)+1)*384]); }
            let v=h.cells.iter().find(|x|x.0==3).unwrap().1.as_embedding().unwrap();
            cosine(&dense,v)
        });
        let y=val[1].unwrap_or_else(||{
            if warm { return q.iter().filter_map(|w| stats.forward[pk(h)].get(w)).sum(); }
            let ts=terms(std::str::from_utf8(bytes(h,6)).unwrap());
            for t in &ts { if let Some(z)=tf.get_mut(t.as_str()) {z.1+=1;} }
            let mut sum=0.;
            for term in &q {
                let (idf,count)=tf.get_mut(term.as_str()).unwrap();
                if *count==0 {continue;}
                sum+=bm25_term_score(*count as f64,ts.len() as f64,stats.avg,*idf,1.2f32 as f64,0.75);
                *count=0;
            }
            sum
        });
        let z=val[2].unwrap_or_else(||if warm {
            let row=&st.sp[pk(h)];
            sparse_query.iter().filter_map(|(t,w)|row.binary_search_by_key(t,|x|x.0).ok().map(|i|(*w as f64)*(row[i].1 as f64))).sum()
        } else {decode_dot(sparse_query,bytes(h,5))});
        values.push([x,y,z]);
    }
    for h in hits.iter_mut(){ h.final_score=0.; }
    for (i,w) in [0.5,0.25,0.25].iter().enumerate() {
        let n=values.len() as f64;
        let mean=values.iter().map(|v|v[i]).sum::<f64>()/n;
        let sd=(values.iter().map(|v|(v[i]-mean).powi(2)).sum::<f64>()/n).sqrt();
        if sd>1e-12 {
            for (h,v) in hits.iter_mut().zip(&values) {h.final_score+=w*(v[i]-mean)/sd;}
        }
    }
}
