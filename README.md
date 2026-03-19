# Mamba-RAG: Local-First Hybrid Retrieval Engine

Mamba-RAG is a high-performance, model-agnostic **Retrieval-Augmented Generation (RAG)** SDK built in Rust. It is specifically designed to run on resource-constrained hardware (e.g., 8GB RAM CPUs) while maintaining deep relational reasoning capabilities through a unique Hybrid Graph-Vector architecture.

## 🚀 Key Features

- **Linear-Scaling Reasoning:** Uses **Mamba-3 (SSM)** architecture to avoid the "Transformer Memory Wall," allowing for massive context windows on standard CPUs.
- **Hybrid Retrieval:** Combines **HNSW Vector Search** (semantic) with a **Knowledge Graph** (relational) to connect fragmented facts across multiple documents.
- **Embedded Persistence:** One-click `save()` and `load()` using binary serialization (`bincode`) for zero-setup portability.
- **Privacy-First:** 100% offline. No data ever leaves your machine. No API keys required.
- **Multi-Format Support:** Native ingestion for **PDF, DOCX, HTML, and Text**.
- **Edge Optimized:** Built in Rust for maximum speed and minimum memory footprint (perfect for 8GB systems).

## 🛠️ Architecture

1.  **Ingestor:** Recursive chunking with paragraph boundary awareness.
2.  **Embedder:** Fast CPU-based embeddings via `fastembed`.
3.  **Knowledge Graph:** Linguistic heuristic layer that automatically links entities (Names, Roles, Projects).
4.  **HNSW Index:** Graph-based proximity search for $O(\log n)$ retrieval.
5.  **Mamba Brain:** Local Mamba-130M inference (pluggable up to 1.5B/7B).

## 📦 Quick Start

```rust
use rag_engine_sdk::RagEngine;
use rag_engine_sdk::mamba_client::MambaClient;

#[tokio::main]
async fn main() -> Result<()> {
    // 1. Initialize Engine
    let mut engine = RagEngine::new(512, 100)?;

    // 2. Plug in the Local Mamba Brain
    let mamba = MambaClient::new()?;
    engine.set_llm_client(Box::new(mamba));

    // 3. Ingest Data (PDF, DOCX, etc.)
    engine.ingest_file("knowledge.pdf").await?;

    // 4. Query with Relational Reasoning
    let answer = engine.answer("How does Project X affect the Q4 budget?", 0.5).await?;
    println!("Answer: {}", answer);

    // 5. Persist the State
    engine.save("engine_state.bin")?;
    
    Ok(())
}
```

## 🏗️ Folder Structure

- `src/`: Core SDK logic (Vector search, Graph links, Mamba implementation).
- `examples/`: Ready-to-run battle tests and usage patterns.
- `data/`: Sample documents for testing multi-format ingestion.
- `models/`: (Ignored) Local directory for Mamba/BERT weights.

## 🤝 Contributing

This project is currently in **Version 3.0 (Alpha)**. We welcome contributions in:
- Agentic reasoning loops (multi-hop logic).
- Hybrid keyword search (BM25 integration).
- Additional local model connectors.

## 📄 License

Apache 2.0 - See [LICENSE](LICENSE) for details.
