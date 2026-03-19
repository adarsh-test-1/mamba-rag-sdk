mod chunker;
mod embedder;
mod extractor;
mod graph;
mod loader;
pub mod mamba_client;

use anyhow::{Result, anyhow};
use async_trait::async_trait;
use chunker::{Chunk, Chunker};
use embedder::Embedder;
use extractor::BertExtractor;
use graph::KnowledgeGraph;
use instant_distance::{Builder, HnswMap, Search};
use serde::{Deserialize, Serialize};
use std::sync::RwLock;

#[async_trait]
pub trait LlmClient: Send + Sync {
    async fn generate(&self, prompt: &str) -> Result<String>;
}

#[derive(Clone, Serialize, Deserialize)]
struct Point {
    vector: Vec<f32>,
    chunk_idx: usize,
}

impl instant_distance::Point for Point {
    fn distance(&self, other: &Self) -> f32 {
        let dot: f32 = self
            .vector
            .iter()
            .zip(&other.vector)
            .map(|(a, b)| a * b)
            .sum();
        let norm_a: f32 = self.vector.iter().map(|a| a * a).sum::<f32>().sqrt();
        let norm_b: f32 = other.vector.iter().map(|b| b * b).sum::<f32>().sqrt();
        if norm_a == 0.0 || norm_b == 0.0 {
            1.0
        } else {
            1.0 - (dot / (norm_a * norm_b))
        }
    }
}

pub struct RagEngine {
    chunker: Chunker,
    embedder: Embedder,
    extractor: BertExtractor,
    knowledge_base: RwLock<Vec<Chunk>>,
    llm_client: Option<Box<dyn LlmClient>>,
    index: RwLock<Option<HnswMap<Point, usize>>>,
    graph: RwLock<KnowledgeGraph>,
}

impl RagEngine {
    pub fn new(chunk_size: usize, overlap: usize) -> Result<Self> {
        Ok(Self {
            chunker: Chunker::new(chunk_size, overlap),
            embedder: Embedder::new()?,
            extractor: BertExtractor::new()?,
            knowledge_base: RwLock::new(Vec::new()),
            llm_client: None,
            index: RwLock::new(None),
            graph: RwLock::new(KnowledgeGraph::new()),
        })
    }

    pub fn save(&self, path: &str) -> Result<()> {
        let kb = self.knowledge_base.read().unwrap();
        let bytes = bincode::serialize(&*kb)?;
        std::fs::write(path, bytes)?;
        Ok(())
    }

    pub fn load(&self, path: &str) -> Result<()> {
        let bytes = std::fs::read(path)?;
        let chunks: Vec<Chunk> = bincode::deserialize(&bytes)?;

        let mut kb = self.knowledge_base.write().unwrap();
        *kb = chunks;

        // Re-build HNSW Index
        let points: Vec<Point> = kb
            .iter()
            .enumerate()
            .map(|(i, c)| Point {
                vector: c.vector.as_ref().unwrap().clone(),
                chunk_idx: i,
            })
            .collect();
        let values: Vec<usize> = (0..points.len()).collect();
        let hnsw = Builder::default().build(points, values);

        let mut index_lock = self.index.write().unwrap();
        *index_lock = Some(hnsw);

        // Re-build Knowledge Graph
        let mut graph_lock = self.graph.write().unwrap();
        *graph_lock = KnowledgeGraph::new();
        for (i, chunk) in kb.iter().enumerate() {
            let entities = self.extractor.extract(&chunk.content)?;
            for entity in entities {
                graph_lock.link_chunk_to_entity(i, &entity);
            }
        }

        Ok(())
    }

    pub fn set_llm_client(&mut self, client: Box<dyn LlmClient>) {
        self.llm_client = Some(client);
    }

    pub async fn ingest(&self, text: &str, source: &str) -> Result<()> {
        let mut chunks = self.chunker.chunk_text(text, source);
        let contents: Vec<String> = chunks.iter().map(|c| c.content.clone()).collect();
        let vectors = self.embedder.embed(contents)?;

        for (chunk, vector) in chunks.iter_mut().zip(vectors.iter()) {
            chunk.vector = Some(vector.clone());
        }

        let mut db = self.knowledge_base.write().unwrap();
        let start_idx = db.len();
        db.extend(chunks);

        // Update HNSW Index
        let points: Vec<Point> = db
            .iter()
            .enumerate()
            .map(|(i, c)| Point {
                vector: c.vector.as_ref().unwrap().clone(),
                chunk_idx: i,
            })
            .collect();

        let values: Vec<usize> = (0..points.len()).collect();
        let hnsw = Builder::default().build(points, values);

        let mut index_lock = self.index.write().unwrap();
        *index_lock = Some(hnsw);

        // Update Knowledge Graph
        let mut graph_lock = self.graph.write().unwrap();
        for (i, chunk) in db.iter().enumerate().skip(start_idx) {
            let entities = self.extractor.extract(&chunk.content)?;
            for entity in entities {
                graph_lock.link_chunk_to_entity(i, &entity);
            }
        }

        Ok(())
    }

    pub async fn ingest_file(&self, path: &str) -> Result<()> {
        let loader = loader::get_loader_for_path(path);
        let content = loader.load(path)?;
        self.ingest(&content, path).await
    }

    pub async fn retrieve(&self, question: &str, top_k: usize) -> Result<Vec<(f32, Chunk)>> {
        let question_vector = self.embedder.embed(vec![question.to_string()])?[0].clone();

        let index_lock = self.index.read().unwrap();
        let db = self.knowledge_base.read().unwrap();
        let graph_lock = self.graph.read().unwrap();

        if let Some(hnsw) = index_lock.as_ref() {
            let mut search = Search::default();
            let query_point = Point {
                vector: question_vector,
                chunk_idx: 0,
            };

            let vector_results: Vec<(f32, usize)> = hnsw
                .search(&query_point, &mut search)
                .take(top_k)
                .map(|item| (1.0 - item.distance, *item.value))
                .collect();

            let mut expanded_indices = Vec::new();
            for (_, chunk_idx) in &vector_results {
                let related = graph_lock.get_related_chunks(*chunk_idx);
                expanded_indices.extend(related);
            }

            let mut final_results = Vec::new();
            let mut seen = std::collections::HashSet::new();

            for (score, idx) in vector_results {
                if seen.insert(idx) {
                    final_results.push((score, db[idx].clone()));
                }
            }

            for idx in expanded_indices {
                if seen.insert(idx) {
                    final_results.push((0.7, db[idx].clone()));
                }
            }

            Ok(final_results)
        } else {
            Ok(vec![])
        }
    }

    pub async fn answer(&self, question: &str, threshold: f32) -> Result<String> {
        let client = self
            .llm_client
            .as_ref()
            .ok_or_else(|| anyhow!("No LLM client configured."))?;

        let relevant_chunks = self.retrieve(question, 3).await?;

        if relevant_chunks.is_empty() || relevant_chunks[0].0 < threshold {
            return Ok(
                "I'm sorry, but I don't have enough verified information to answer that question."
                    .to_string(),
            );
        }

        let context = relevant_chunks
            .iter()
            .map(|(score, chunk)| {
                format!(
                    "[Source: {}, Score: {:.2}]\n{}",
                    chunk.source, score, chunk.content
                )
            })
            .collect::<Vec<_>>()
            .join("\n---\n");

        let prompt = format!(
            "Use the provided context to answer the question. If the context contains multiple sources, synthesize them.\n\nContext:\n{}\n\nQuestion: {}\n\nAnswer:",
            context, question
        );

        client.generate(&prompt).await
    }
}
