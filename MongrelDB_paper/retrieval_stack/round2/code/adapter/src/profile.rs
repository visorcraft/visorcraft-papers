use super::*;
use mongreldb_core::query::Rerank;
use mongreldb_core::{
    EmbeddingError, EmbeddingProviderRef, EmbeddingSource, ExecutionControl, RerankProvider,
    SparseEmbeddingProvider, SparseRole,
};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::net::TcpStream;
use std::sync::Mutex;

fn stack_root() -> String {
    std::env::var("FV_ROOT").unwrap_or_else(|_| {
        format!("{}/retrieval_stack", std::env::var("MONGRELDB_BENCH_ROOT").unwrap_or_else(|_| ".".into()))
    })
}
struct Model {
    identity: EmbeddingProviderRef,
    stream: Mutex<BufReader<TcpStream>>,
}

fn rpc(stream: &mut BufReader<TcpStream>, q: J, timeout: Duration) -> Res<J> {
    let tcp = stream.get_mut();
    tcp.set_read_timeout(Some(timeout))
        .map_err(|e| e.to_string())?;
    tcp.set_write_timeout(Some(timeout))
        .map_err(|e| e.to_string())?;
    let mut line = serde_json::to_vec(&q).unwrap();
    line.push(b'\n');
    tcp.write_all(&line).map_err(|e| e.to_string())?;
    line.clear();
    stream
        .take(32 * 1024 * 1024)
        .read_until(b'\n', &mut line)
        .map_err(|e| e.to_string())?;
    if line.last() != Some(&b'\n') {
        return Err("missing or oversized model reply".into());
    }
    let r: J = serde_json::from_slice(&line).map_err(|e| e.to_string())?;
    if r.get("err").is_some() {
        return Err("model service error".into());
    }
    Ok(r)
}

fn json_file(path: &str) -> J {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

impl Model {
    fn open(cfg: &J) -> Arc<Self> {
        let key = cfg["model"].as_str().unwrap();
        assert!(matches!(key, "granite_sparse" | "ce_bge_base"));
        let tcp = TcpStream::connect("127.0.0.1:58711").unwrap();
        tcp.set_nodelay(true).unwrap();
        let mut stream = BufReader::new(tcp);
        let info = rpc(&mut stream, json!({"op":"info"}), Duration::from_secs(30)).unwrap();
        let manifest = json_file(&format!("{}/models/manifest.json", stack_root()));
        let model = &manifest[key];
        assert_eq!(info["models"][key], *model);
        assert_eq!(model["id"], cfg["id"]);
        assert_eq!(model["revision"], cfg["revision"]);
        assert_eq!(cfg["max_sequence_length"], 512);
        let path = model["path"].as_str().unwrap();
        let digest = |name: &str| {
            let mut hash = Sha256::new();
            let mut file = std::fs::File::open(format!("{path}/{name}")).unwrap();
            let mut buf = [0; 65536];
            loop {
                let n = file.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                hash.update(&buf[..n]);
            }
            hash.finalize().into()
        };
        let identity = EmbeddingProviderRef {
            provider_id: key.into(),
            provider_version: "model_server-v1".into(),
            model_id: model["id"].as_str().unwrap().into(),
            model_version: model["revision"].as_str().unwrap().into(),
            model_artifact_sha256: digest("model.safetensors"),
            tokenizer_sha256: digest("tokenizer.json"),
            preprocessing_sha256: Sha256::digest(format!("{key}:fp16:512:doc/query:raw")).into(),
            dimension: if key == "granite_sparse" {
                json_file(&format!("{path}/config.json"))["vocab_size"]
                    .as_u64()
                    .unwrap() as u32
            } else {
                1
            },
            normalization: Default::default(),
        };
        Arc::new(Self {
            identity,
            stream: Mutex::new(stream),
        })
    }
    fn error(&self, message: String) -> EmbeddingError {
        EmbeddingError::ProviderFailed {
            provider: self.identity.provider_id.clone(),
            message,
        }
    }
    fn call(&self, q: J, control: &ExecutionControl) -> Result<J, EmbeddingError> {
        let mut stream = self
            .stream
            .lock()
            .map_err(|_| self.error("model connection poisoned".into()))?;
        let timeout = control
            .remaining_duration()
            .unwrap_or(Duration::from_secs(120));
        let result = rpc(&mut stream, q, timeout);
        if result.is_err() {
            let _ = stream.get_mut().shutdown(std::net::Shutdown::Both);
        }
        result.map_err(|e| self.error(e))
    }
}

impl SparseEmbeddingProvider for Model {
    fn semantic_identity(&self) -> EmbeddingProviderRef {
        self.identity.clone()
    }
    fn embed_sparse(
        &self,
        role: SparseRole,
        texts: &[&str],
        control: &ExecutionControl,
    ) -> Result<Vec<Vec<(u32, f32)>>, EmbeddingError> {
        let doc = role == SparseRole::Document;
        let mut r = self.call(json!({"op":"sparse","model":self.identity.provider_id,"mode":if doc {"doc"} else {"query"},"cached":doc,"texts":texts}),control)?;
        serde_json::from_value(r["vecs"].take()).map_err(|e| self.error(e.to_string()))
    }
}
impl RerankProvider for Model {
    fn semantic_identity(&self) -> EmbeddingProviderRef {
        self.identity.clone()
    }
    fn rerank(
        &self,
        query: &str,
        documents: &[&str],
        control: &ExecutionControl,
    ) -> Result<Vec<f64>, EmbeddingError> {
        let mut r = self.call(
            json!({"op":"rerank","model":self.identity.provider_id,"query":query,"docs":documents}),
            control,
        )?;
        serde_json::from_value(r["scores"].take()).map_err(|e| self.error(e.to_string()))
    }
}

pub struct Profile {
    frozen: J,
    rrf: u32,
    source: Option<EmbeddingSource>,
    ce: Option<EmbeddingProviderRef>,
    lexical: bool,
}

fn count(v: &J) -> usize {
    v.as_u64().unwrap() as usize
}

impl Profile {
    pub fn new(c: &J, db: &Database) -> Self {
        let frozen = json_file(&format!("{}/results/frozen_config.json", stack_root()));
        let name = c["profile"].as_str().unwrap();
        assert!(matches!(name, "stack" | "stackrr" | "lex" | "rrf"));
        let rrf = u32::try_from(
            c["rrf"]
                .as_u64()
                .unwrap_or_else(|| frozen["same_pipeline_rrf"].as_u64().unwrap()),
        )
        .unwrap();
        let source = matches!(name, "stack" | "stackrr").then(|| {
            let sp = &frozen["stack"]["retrievers"]["sparse"];
            let model = Model::open(sp);
            db.embedding_providers()
                .register_sparse(model.clone())
                .unwrap();
            EmbeddingSource::GeneratedSparse {
                source_column: 6,
                provider: model.identity.clone(),
                max_terms_doc: count(&sp["max_terms_doc"]),
                max_terms_query: count(&sp["max_terms_query"]),
            }
        });
        let ce = (name == "stackrr").then(|| {
            let model = Model::open(&frozen["stack_rerank"]["rerank"]);
            db.embedding_providers()
                .register_rerank(model.clone())
                .unwrap();
            model.identity.clone()
        });
        Self {
            frozen,
            rrf,
            source,
            ce,
            lexical: name == "lex",
        }
    }

    pub fn schema(&self, cols: &mut Vec<ColumnDef>, ixs: &mut Vec<IndexDef>) {
        let legs = &self.frozen["stack"]["retrievers"];
        let d = &legs["dense"];
        let ann = ixs[0].options.ann.as_mut().unwrap();
        ann.m = count(&d["m"]);
        ann.ef_construction = count(&d["ef_construction"]);
        ann.ef_search = count(&d["ef_search"]);
        ixs.iter_mut()
            .find(|i| i.kind == IndexKind::Bm25)
            .unwrap()
            .options
            .bm25 = Some(serde_json::from_value(legs["bm25"].clone()).unwrap());
        if self.source.is_some() {
            let mut col = col(7, "learned", TypeId::Bytes, false);
            col.embedding_source = self.source.clone();
            cols.push(col);
            ixs.push(idx("learned", 7, IndexKind::Sparse));
        }
    }

    pub fn configure(&self, req: &mut SearchRequest, leg: &str) {
        req.fusion = Fusion::ReciprocalRank { constant: self.rrf };
        if self.source.is_none() && !self.lexical {
            return;
        }
        let legs = &self.frozen["stack"]["retrievers"];
        let lex = &self.frozen["lexical_only"];
        let mut text = String::new();
        for named in &mut req.retrievers {
            match &mut named.retriever {
                Retriever::Ann { k, .. } => {
                    *k = count(&legs["dense"]["k"]);
                    named.weight = legs["dense"]["weight"].as_f64().unwrap();
                }
                Retriever::Bm25 { k, query, .. } => {
                    text = query.clone();
                    *k = count(&legs["bm25"]["k"]);
                    named.weight = legs["bm25"]["weight"].as_f64().unwrap();
                    if self.lexical {
                        *k = count(&lex["k"]);
                        named.weight = 1.0;
                        req.limit = count(&lex["limit"]);
                        let weight = lex["score"]
                            .as_str()
                            .unwrap()
                            .split_once("+ ")
                            .unwrap()
                            .1
                            .split_whitespace()
                            .next()
                            .unwrap()
                            .parse()
                            .unwrap();
                        req.rerank = Some(Rerank::AdjacentPairs {
                            candidate_limit: *k,
                            weight,
                        });
                        return;
                    }
                }
                _ => unreachable!(),
            }
        }
        req.limit = count(&self.frozen["stack"]["limit"]);
        if leg == "sparse" {
            req.retrievers.clear();
        }
        let sp = &legs["sparse"];
        req.retrievers.push(NamedRetriever {
            name: "l".into(),
            weight: sp["weight"].as_f64().unwrap(),
            retriever: Retriever::LearnedSparse {
                column_id: 7,
                query: text.clone(),
                k: count(&sp["k"]),
            },
        });
        req.fusion = Fusion::WeightedZScore;
        if let Some(provider) = &self.ce {
            let rr = &self.frozen["stack_rerank"]["rerank"];
            req.rerank = Some(Rerank::CrossEncoder {
                text_column: 6,
                query: text,
                provider: provider.clone(),
                candidate_limit: count(&rr["candidate_limit"]),
                weight: rr["raw_logit_weight"].as_f64().unwrap(),
            });
        }
    }
}
