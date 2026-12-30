#![allow(dead_code)]
use mongreldb_core::{query::AiExecutionContext,Result};
use std::{collections::{BinaryHeap,HashSet,HashMap},cmp::Reverse};
const MAX_HNSW_LEVEL:i32=32;
fn units(n:usize,q:usize)->usize {n.div_ceil(q).max(1)}
#[derive(Default)]
struct VisitedSet {
    marks: Vec<u32>,
    gen: u32,
}

impl Clone for VisitedSet {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl VisitedSet {
    fn reset(&mut self, len: usize) {
        if self.marks.len() < len {
            self.marks.resize(len, 0);
        }
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.marks.fill(0);
            self.gen = 1;
        }
    }

    #[inline]
    fn insert(&mut self, node: usize) -> bool {
        if node >= self.marks.len() {
            self.marks.resize(node + 1, 0);
        }
        let slot = &mut self.marks[node];
        if *slot == self.gen {
            false
        } else {
            *slot = self.gen;
            true
        }
    }
}

fn l2_norm(v: &[f32]) -> f64 {
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let (chunks, remainder) = v.as_chunks::<4>();
    for c in chunks {
        let x0 = f64::from(c[0]);
        let x1 = f64::from(c[1]);
        let x2 = f64::from(c[2]);
        let x3 = f64::from(c[3]);
        s0 += x0 * x0;
        s1 += x1 * x1;
        s2 += x2 * x2;
        s3 += x3 * x3;
    }
    let mut rem = 0.0f64;
    for &x in remainder {
        let xd = f64::from(x);
        rem += xd * xd;
    }
    ((s0 + s1) + (s2 + s3) + rem).sqrt()
}

#[inline]
fn dot_product(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "dot_product dimension mismatch");
    let mut d0 = 0.0f64;
    let mut d1 = 0.0f64;
    let mut d2 = 0.0f64;
    let mut d3 = 0.0f64;
    let (ac, a_rem) = a.as_chunks::<4>();
    let (bc, b_rem) = b.as_chunks::<4>();
    for (x, y) in ac.iter().zip(bc.iter()) {
        d0 += f64::from(x[0]) * f64::from(y[0]);
        d1 += f64::from(x[1]) * f64::from(y[1]);
        d2 += f64::from(x[2]) * f64::from(y[2]);
        d3 += f64::from(x[3]) * f64::from(y[3]);
    }
    let mut rem = 0.0f64;
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        rem += f64::from(x) * f64::from(y);
    }
    (d0 + d1) + (d2 + d3) + rem
}

#[inline]
fn cosine_distance_with_norms(a: &[f32], norm_a: f64, b: &[f32], norm_b: f64) -> f32 {
    assert_eq!(a.len(), b.len(), "cosine_distance dimension mismatch");
    if norm_a == 0.0 || norm_b == 0.0 {
        return 1.0;
    }
    let denom = norm_a * norm_b;
    if denom == 0.0 || !denom.is_finite() {
        return 1.0;
    }
    let cos = (dot_product(a, b) / denom).clamp(-1.0, 1.0);
    (1.0 - cos) as f32
}



pub(crate) fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    cosine_distance_with_norms(a, l2_norm(a), b, l2_norm(b))
}


#[derive(Clone, Copy, Debug)]
struct DistF32(f32);

impl PartialEq for DistF32 {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0) == std::cmp::Ordering::Equal
    }
}
impl Eq for DistF32 {}
impl PartialOrd for DistF32 {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for DistF32 {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

#[derive(Default)]
struct DenseInsertScratch {
    visited: VisitedSet,
    candidates: BinaryHeap<Reverse<(DistF32, usize)>>,
    results: BinaryHeap<(DistF32, RowId, usize)>,
    scored: Vec<(f32, usize)>,
    evicted: Vec<usize>,
}

impl Clone for DenseInsertScratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}

pub struct DenseHnsw {
    diversify:bool, recip:bool,
    dim: usize,
    m: usize,
    ef_construction: usize,
    entry: Option<usize>,
    max_level: i32,
    vectors: Vec<Vec<f32>>,
    row_ids: Vec<RowId>,
    graph: Vec<Vec<Vec<usize>>>, 
    rng_state: u64,
    norms: Vec<f64>,
    in_degree: Vec<Vec<u32>>,
    scratch: DenseInsertScratch,
    
    
    row_to_latest_node: HashMap<RowId, usize>,
}

impl DenseHnsw {
    pub fn new(dim: usize, m: usize, ef_construction: usize) -> Self {
        Self {
            diversify:false, recip:false, dim,
            m,
            ef_construction,
            entry: None,
            max_level: 0,
            vectors: Vec::new(),
            row_ids: Vec::new(),
            graph: Vec::new(),
            rng_state: 0x9E37_79B9_7F4A_7C15, 
            norms: Vec::new(),
            in_degree: Vec::new(),
            scratch: DenseInsertScratch::default(),
            row_to_latest_node: HashMap::new(),
        }
    }

    fn rebuild_row_to_latest_node(&mut self) {
        self.row_to_latest_node.clear();
        self.row_to_latest_node.reserve(self.row_ids.len());
        for (node, row_id) in self.row_ids.iter().copied().enumerate() {
            self.row_to_latest_node.insert(row_id, node);
        }
    }

    pub(crate) fn contains_row(&self, row_id: RowId) -> bool {
        self.row_to_latest_node.contains_key(&row_id)
    }

    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }

    pub(crate) fn options(&self) -> (usize, usize) {
        (self.m, self.ef_construction)
    }

    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    pub(crate) fn entries(&self) -> impl Iterator<Item = (Vec<f32>, RowId)> + '_ {
        self.vectors
            .iter()
            .cloned()
            .zip(self.row_ids.iter().copied())
    }

    fn next_uniform(&mut self) -> f64 {
        self.rng_state = self.rng_state.wrapping_add(0x6D2B_79F5);
        let mut z = self.rng_state;
        z = (z ^ (z >> 15)).wrapping_mul(z | 1);
        z ^= z.wrapping_add((z << 7) ^ (z >> 6)).wrapping_mul(z | 61);
        ((z ^ (z >> 14)) >> 8) as f64 / ((1u64 << 56) as f64)
    }

    fn random_level(&mut self) -> i32 {
        let u = self.next_uniform();
        let ml = 1.0 / (self.m.max(2) as f64).ln();
        ((-u.ln() * ml) as i32).clamp(0, MAX_HNSW_LEVEL)
    }

    
    pub fn try_insert(&mut self, vec: Vec<f32>, row_id: RowId) -> Result<()> {
        self.insert_with_checkpoint(vec, row_id, || Ok(()))
    }

    
    
    pub fn insert(&mut self, vec: Vec<f32>, row_id: RowId) {
        self.try_insert(vec, row_id)
            .expect("unlimited Dense HNSW insertion cannot fail");
    }

    
    pub(crate) fn insert_with_checkpoint<F>(
        &mut self,
        vec: Vec<f32>,
        row_id: RowId,
        mut checkpoint: F,
    ) -> Result<()>
    where
        F: FnMut() -> Result<()>,
    {
        if vec.len() != self.dim {
            return Err(mongreldb_core::MongrelError::InvalidArgument(format!(
                "dense vector length {} does not match index dim {}",
                vec.len(),
                self.dim
            )));
        }
        if !vec.iter().all(|x| x.is_finite()) {
            return Err(mongreldb_core::MongrelError::InvalidArgument(
                "dense vector contains non-finite value".into(),
            ));
        }
        checkpoint()?;
        let node = self.vectors.len();
        let level = self.random_level();
        let norm = l2_norm(&vec);
        self.vectors.push(vec);
        self.norms.push(norm);
        self.row_ids.push(row_id);
        self.row_to_latest_node.insert(row_id, node);
        self.graph.push((0..=level).map(|_| Vec::new()).collect());
        self.in_degree.push(vec![0u32; (level + 1) as usize]);

        if self.entry.is_none() {
            self.entry = Some(node);
            self.max_level = level;
            return Ok(());
        }
        let entry = self.entry.unwrap();
        let mut ep: Vec<(f32, usize)> = vec![(
            cosine_distance_with_norms(
                &self.vectors[node],
                norm,
                &self.vectors[entry],
                self.norms[entry],
            ),
            entry,
        )];

        for lc in ((level + 1)..=self.max_level).rev() {
            ep = Self::search_layer_insert_with_checkpoint(
                &self.vectors,
                &self.norms,
                &self.row_ids,
                &self.graph,
                &mut self.scratch,
                node,
                &ep,
                1,
                lc as usize,
                &mut checkpoint,
            )?;
        }
        for lc in (0..=level.min(self.max_level)).rev() {
            let layer = lc as usize;
            let candidates = Self::search_layer_insert_with_checkpoint(
                &self.vectors,
                &self.norms,
                &self.row_ids,
                &self.graph,
                &mut self.scratch,
                node,
                &ep,
                self.ef_construction,
                layer,
                &mut checkpoint,
            )?;
            let m_layer = if lc == 0 { self.m * 2 } else { self.m };
            let mut chosen = candidates.clone();
            chosen.sort_by(|(da, _), (db, _)| da.total_cmp(db));
            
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
            chosen.truncate(m_layer);
            let neighbors: Vec<usize> = chosen.iter().map(|(_, n)| *n).collect();
            
            
            
            
            let bridge = neighbors.first().copied();
            for &n in &neighbors {
                self.in_degree[n][layer] += 1;
            }
            self.graph[node][layer] = neighbors.clone();
            for &n in &neighbors {
                checkpoint()?;
                self.graph[n][layer].push(node);
                self.in_degree[node][layer] += 1;
                if self.graph[n][layer].len() > m_layer {
                    self.scratch.scored.clear();
                    {
                        let nv = &self.vectors[n];
                        let nn = self.norms[n];
                        for &x in &self.graph[n][layer] {
                            self.scratch.scored.push((
                                cosine_distance_with_norms(nv, nn, &self.vectors[x], self.norms[x]),
                                x,
                            ));
                        }
                    }
                    self.scratch
                        .scored
                        .sort_by(|(da, _), (db, _)| da.total_cmp(db));
                    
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
self.scratch.evicted.clear();
                    self.scratch
                        .evicted
                        .extend(self.scratch.scored.iter().skip(m_layer).map(|(_, x)| *x));
                    let adj = &mut self.graph[n][layer];
                    adj.clear();
                    adj.extend(self.scratch.scored.iter().take(m_layer).map(|(_, x)| *x));
                    for idx in 0..self.scratch.evicted.len() {
                        let e = self.scratch.evicted[idx];
                        debug_assert!(self.in_degree[e][layer] > 0);
                        self.in_degree[e][layer] -= 1;
                    }
                    
                    
                    
                    for idx in 0..self.scratch.evicted.len() {
                        let e = self.scratch.evicted[idx];
                        if e == node {
                            continue;
                        }
                        if !self.has_incoming_edge(e, layer) {
                            self.preserve_into_new_node_adj_dense(node, e, layer, m_layer);
                        }
                    }
                }
            }
            
            if !self.has_incoming_edge(node, layer) {
                if let Some(bridge) = bridge {
                    let force_evicted =
                        self.force_bounded_edge_cosine(bridge, node, layer, m_layer);
                    if let Some(e) = force_evicted {
                        if e != node && !self.has_incoming_edge(e, layer) {
                            self.preserve_into_new_node_adj_dense(node, e, layer, m_layer);
                        }
                    }
                }
            }
            ep = candidates;
        }
        if level > self.max_level {
            self.max_level = level;
            self.entry = Some(node);
        }
        Ok(())
    }

    
    
    
    
    fn force_bounded_edge_cosine(
        &mut self,
        owner: usize,
        new_node: usize,
        layer: usize,
        degree_limit: usize,
    ) -> Option<usize> {
        if self.graph[owner][layer].contains(&new_node) {
            return None;
        }
        if self.graph[owner][layer].len() < degree_limit {
            self.graph[owner][layer].push(new_node);
            self.in_degree[new_node][layer] += 1;
            return None;
        }
        let owner_vec = &self.vectors[owner];
        let owner_norm = self.norms[owner];
        let mut worst_pos: usize = 0;
        let mut worst_d: f32 = -1.0;
        for (pos, &x) in self.graph[owner][layer].iter().enumerate() {
            let d =
                cosine_distance_with_norms(owner_vec, owner_norm, &self.vectors[x], self.norms[x]);
            if d >= worst_d {
                worst_d = d;
                worst_pos = pos;
            }
        }
        let evicted = self.graph[owner][layer][worst_pos];
        self.graph[owner][layer][worst_pos] = new_node;
        debug_assert!(self.in_degree[evicted][layer] > 0);
        self.in_degree[evicted][layer] -= 1;
        self.in_degree[new_node][layer] += 1;
        Some(evicted)
    }

    
    
    #[inline]
    fn has_incoming_edge(&self, node: usize, layer: usize) -> bool {
        self.in_degree
            .get(node)
            .and_then(|layers| layers.get(layer))
            .is_some_and(|&deg| deg > 0)
    }

    
    
    
    fn preserve_into_new_node_adj_dense(
        &mut self,
        new_node: usize,
        evicted_node: usize,
        layer: usize,
        degree_limit: usize,
    ) {
        if self.graph[new_node][layer].contains(&evicted_node) {
            return;
        }
        if self.graph[new_node][layer].len() < degree_limit {
            self.graph[new_node][layer].push(evicted_node);
            self.in_degree[evicted_node][layer] += 1;
            return;
        }
        let nv = &self.vectors[new_node];
        let nn = self.norms[new_node];
        let mut worst_pos: usize = 0;
        let mut worst_d: f32 = -1.0;
        for (pos, &x) in self.graph[new_node][layer].iter().enumerate() {
            let d = cosine_distance_with_norms(nv, nn, &self.vectors[x], self.norms[x]);
            if d >= worst_d {
                worst_d = d;
                worst_pos = pos;
            }
        }
        
        
        
        let displaced = self.graph[new_node][layer][worst_pos];
        self.graph[new_node][layer][worst_pos] = evicted_node;
        debug_assert!(self.in_degree[displaced][layer] > 0);
        self.in_degree[displaced][layer] -= 1;
        self.in_degree[evicted_node][layer] += 1;
    }

    
    pub fn try_search(&self, query: &[f32], k: usize, ef: usize) -> Result<Vec<(RowId, f32)>> {
        
        
        
        
        
        let ef = ef.max(k.saturating_mul(2));
        self.search_with_context(query, k, ef, None)
    }

    
    
    pub fn search(&self, query: &[f32], k: usize, ef: usize) -> Vec<(RowId, f32)> {
        self.try_search(query, k, ef)
            .expect("context-free dense HNSW search cannot fail")
    }

    pub fn search_with_context(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        context: Option<&AiExecutionContext>,
    ) -> Result<Vec<(RowId, f32)>> {
        if query.len() != self.dim {
            return Err(mongreldb_core::MongrelError::InvalidArgument(format!(
                "dense query length {} does not match index dim {}",
                query.len(),
                self.dim
            )));
        }
        if !query.iter().all(|x| x.is_finite()) {
            return Err(mongreldb_core::MongrelError::InvalidArgument(
                "dense query contains non-finite value".into(),
            ));
        }
        let Some(entry) = self.entry else {
            return Ok(Vec::new());
        };
        let query_norm = l2_norm(query);
        let ef = ef.max(k);
        if ef >= self.vectors.len() {
            let mut results = Vec::with_capacity(self.vectors.len());
            for (node, vector) in self.vectors.iter().enumerate() {
                if let Some(context) = context {
                    context.consume(units(
                        self.dim,
                        64,
                    ))?;
                }
                results.push((
                    cosine_distance_with_norms(query, query_norm, vector, self.norms[node]),
                    node,
                ));
            }
            results.sort_by(|(da, na), (db, nb)| {
                da.total_cmp(db)
                    .then_with(|| self.row_ids[*na].cmp(&self.row_ids[*nb]))
            });
            return Ok(results
                .into_iter()
                .take(k)
                .map(|(distance, node)| (self.row_ids[node], distance))
                .collect());
        }
        if let Some(context) = context {
            context.consume(units(
                self.dim,
                64,
            ))?;
        }
        let mut ep: Vec<(f32, usize)> = vec![(
            cosine_distance_with_norms(query, query_norm, &self.vectors[entry], self.norms[entry]),
            entry,
        )];
        for lc in (1..=self.max_level).rev() {
            ep = self.search_layer_with_context(query, query_norm, ep, 1, lc, context)?;
        }
        let mut results = self.search_layer_with_context(query, query_norm, ep, ef, 0, context)?;
        results.sort_by(|(da, na), (db, nb)| {
            da.total_cmp(db)
                .then_with(|| self.row_ids[*na].cmp(&self.row_ids[*nb]))
        });
        Ok(results
            .into_iter()
            .take(k)
            .map(|(d, n)| (self.row_ids[n], d))
            .collect())
    }

    
    pub fn score_subset_with_context(
        &self,
        query: &[f32],
        row_ids: &[RowId],
        k: usize,
        context: Option<&AiExecutionContext>,
    ) -> Result<Vec<(RowId, f32)>> {
        if query.len() != self.dim {
            return Err(mongreldb_core::MongrelError::InvalidArgument(format!(
                "dense query length {} does not match index dim {}",
                query.len(),
                self.dim
            )));
        }
        if !query.iter().all(|x| x.is_finite()) {
            return Err(mongreldb_core::MongrelError::InvalidArgument(
                "dense query contains non-finite value".into(),
            ));
        }
        if k == 0 || row_ids.is_empty() {
            return Ok(Vec::new());
        }
        let query_norm = l2_norm(query);
        let mut scored = Vec::with_capacity(row_ids.len());
        for &row_id in row_ids {
            let Some(&node) = self.row_to_latest_node.get(&row_id) else {
                continue;
            };
            if let Some(context) = context {
                context.consume(units(
                    self.dim,
                    64,
                ))?;
            }
            scored.push((
                row_id,
                cosine_distance_with_norms(
                    query,
                    query_norm,
                    &self.vectors[node],
                    self.norms[node],
                ),
            ));
        }
        scored.sort_by(|(left_id, left_d), (right_id, right_d)| {
            left_d
                .total_cmp(right_d)
                .then_with(|| left_id.cmp(right_id))
        });
        scored.truncate(k);
        Ok(scored)
    }

    #[allow(clippy::too_many_arguments)]
    fn search_layer_insert_with_checkpoint<F>(
        vectors: &[Vec<f32>],
        norms: &[f64],
        row_ids: &[RowId],
        graph: &[Vec<Vec<usize>>],
        scratch: &mut DenseInsertScratch,
        query_node: usize,
        entry_points: &[(f32, usize)],
        ef: usize,
        layer: usize,
        checkpoint: &mut F,
    ) -> Result<Vec<(f32, usize)>>
    where
        F: FnMut() -> Result<()>,
    {
        let query = &vectors[query_node];
        let query_norm = norms[query_node];
        scratch.visited.reset(vectors.len());
        scratch.candidates.clear();
        scratch.results.clear();
        for &(distance, node) in entry_points {
            scratch.visited.insert(node);
            scratch.candidates.push(Reverse((DistF32(distance), node)));
            scratch
                .results
                .push((DistF32(distance), row_ids[node], node));
        }

        while let Some(Reverse((candidate_distance, candidate))) = scratch.candidates.pop() {
            checkpoint()?;
            let worst = scratch
                .results
                .peek()
                .map(|(distance, _, _)| distance.0)
                .unwrap_or(f32::INFINITY);
            if candidate_distance.0 > worst && scratch.results.len() >= ef {
                break;
            }
            for &neighbor in &graph[candidate][layer] {
                checkpoint()?;
                if scratch.visited.insert(neighbor) {
                    let distance = cosine_distance_with_norms(
                        query,
                        query_norm,
                        &vectors[neighbor],
                        norms[neighbor],
                    );
                    scratch
                        .candidates
                        .push(Reverse((DistF32(distance), neighbor)));
                    let worst_key = scratch
                        .results
                        .peek()
                        .map(|(distance, row_id, _)| (*distance, *row_id))
                        .unwrap_or((DistF32(f32::INFINITY), RowId(u64::MAX)));
                    if (DistF32(distance), row_ids[neighbor]) < worst_key
                        || scratch.results.len() < ef
                    {
                        scratch
                            .results
                            .push((DistF32(distance), row_ids[neighbor], neighbor));
                        if scratch.results.len() > ef {
                            scratch.results.pop();
                        }
                    }
                }
            }
        }
        Ok(scratch
            .results
            .drain()
            .map(|(distance, _, node)| (distance.0, node))
            .collect())
    }

    fn search_layer_with_context(
        &self,
        query: &[f32],
        query_norm: f64,
        entry_points: Vec<(f32, usize)>,
        ef: usize,
        layer: i32,
        context: Option<&AiExecutionContext>,
    ) -> Result<Vec<(f32, usize)>> {
        let mut visited: HashSet<usize> = HashSet::with_capacity(ef.saturating_mul(4).max(16));
        for &(_, n) in &entry_points {
            visited.insert(n);
        }
        let mut candidates: BinaryHeap<Reverse<(DistF32, usize)>> = entry_points
            .iter()
            .map(|(d, n)| Reverse((DistF32(*d), *n)))
            .collect();
        let mut results: BinaryHeap<(DistF32, RowId, usize)> = entry_points
            .iter()
            .map(|(d, n)| (DistF32(*d), self.row_ids[*n], *n))
            .collect();
        while let Some(Reverse((cd, c))) = candidates.pop() {
            if let Some(context) = context {
                context.checkpoint()?;
            }
            let worst = results.peek().map(|(d, _, _)| d.0).unwrap_or(f32::INFINITY);
            if cd.0 > worst && results.len() >= ef {
                break;
            }
            for &e in &self.graph[c][layer as usize] {
                if visited.insert(e) {
                    if let Some(context) = context {
                        context.consume(units(
                            self.dim,
                            64,
                        ))?;
                    }
                    let d = cosine_distance_with_norms(
                        query,
                        query_norm,
                        &self.vectors[e],
                        self.norms[e],
                    );
                    candidates.push(Reverse((DistF32(d), e)));
                    let worst_key = results
                        .peek()
                        .map(|(distance, row_id, _)| (*distance, *row_id))
                        .unwrap_or((DistF32(f32::INFINITY), RowId(u64::MAX)));
                    if (DistF32(d), self.row_ids[e]) < worst_key || results.len() < ef {
                        results.push((DistF32(d), self.row_ids[e], e));
                        if results.len() > ef {
                            results.pop();
                        }
                    }
                }
            }
        }
        Ok(results.into_iter().map(|(d, _, n)| (d.0, n)).collect())
    }

    
    
    pub fn degree_limit_for_layer(&self, layer: usize) -> usize {
        if layer == 0 {
            self.m * 2
        } else {
            self.m
        }
    }

    
    
    
    
    pub fn reachable_from_entry(&self, layer: usize) -> Vec<RowId> {
        let Some(entry) = self.entry else {
            return Vec::new();
        };
        if layer > self.max_level as usize {
            return Vec::new();
        }
        let mut visited: HashSet<usize> = HashSet::new();
        let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
        visited.insert(entry);
        queue.push_back(entry);
        let mut order = Vec::new();
        while let Some(node) = queue.pop_front() {
            order.push(self.row_ids[node]);
            for &n in &self.graph[node][layer] {
                if visited.insert(n) {
                    queue.push_back(n);
                }
            }
        }
        order
    }

    
    pub fn max_adjacency_at(&self, layer: usize) -> usize {
        self.graph
            .iter()
            .filter(|adj| layer < adj.len())
            .map(|adj| adj[layer].len())
            .max()
            .unwrap_or(0)
    }

    
    pub fn top_layer(&self) -> i32 {
        self.max_level
    }

    
    pub fn node_count(&self) -> usize {
        self.vectors.len()
    }

}
use mongreldb_core::{RowId};
use serde_json::json;
use std::time::Instant;
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let n: usize = args[2].parse().unwrap();
    let v: Vec<f32> = std::fs::read(&args[1]).unwrap().chunks_exact(4)
        .map(|a| f32::from_le_bytes(a.try_into().unwrap())).collect();
    let (m, efc) = (args[3].parse().unwrap(),args[4].parse().unwrap());
    let mut g = DenseHnsw::new(384,m,efc);
    g.diversify=matches!(args[5].as_str(),"diverse"|"both"); g.recip=matches!(args[5].as_str(),"recip"|"both"); let start=Instant::now();
    for (i,x) in v.chunks_exact(384).take(n).enumerate() {
        g.insert(x.to_vec(),RowId(i as u64));
    }
    let reachable:std::collections::HashSet<_> = g.reachable_from_entry(0).into_iter().map(|x|x.0 as usize).collect();
    let missing:Vec<_>=(0..n).filter(|i| !reachable.contains(i)).collect();
    let mut out=json!({"build_s":start.elapsed().as_secs_f64(),"reachable":reachable.len(),"unreachable":missing});
    let widths = if false {vec![50,100,150,200,300,500,1000,n-1,n]} else {vec![100,200]};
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
