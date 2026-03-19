use anyhow::Result;
use rag_engine_sdk::RagEngine;
use rag_engine_sdk::mamba_client::MambaClient;

#[tokio::main]
async fn main() -> Result<()> {
    // 1. Initialize the Engine (Standard chunk size)
    let mut engine = RagEngine::new(512, 100)?;

    // 2. Initialize the Local Mamba-130M Brain
    println!("Loading Local Mamba-130M Brain...");
    let mamba = MambaClient::new()?;
    engine.set_llm_client(Box::new(mamba));

    // 3. Ingest Data
    println!("Ingesting DePIN.pdf (1.3MB technical document)...");
    engine.ingest_file("DePIN.pdf").await?;

    // 4. Analysis Test: The Question
    let question = "What are the core components and benefits of DePIN (Decentralized Physical Infrastructure Networks)?";
    println!("\nUser Question: {}", question);
    println!("--------------------------------------------------");

    // 5. Generate Answer
    println!("Mamba is thinking (Analyzing PDF context)...");
    let answer = engine.answer(question, 0.1).await?;

    println!("\nFinal Answer:\n{}", answer);
    println!("--------------------------------------------------");

    Ok(())
}
