use anyhow::Result;
use async_trait::async_trait;
use rag_engine_sdk::{LlmClient, RagEngine};
use std::time::Instant;

struct LargeTestLlm;

#[async_trait]
impl LlmClient for LargeTestLlm {
    async fn generate(&self, prompt: &str) -> Result<String> {
        let has_ceo_context = prompt.contains("large_ceo_history.txt");
        let has_budget_context = prompt.contains("large_financial_report.txt");

        if has_ceo_context && has_budget_context {
            Ok("SUCCESS: Verified high-volume context retrieval.".to_string())
        } else {
            Ok(format!(
                "FAILURE: CEO Context: {}, Budget Context: {}",
                has_ceo_context, has_budget_context
            ))
        }
    }
}

#[tokio::test]
async fn test_large_file_retrieval() -> Result<()> {
    // 1. INCREASE CHUNK SIZE (2048) to reduce CPU inferences
    let mut engine = RagEngine::new(2048, 100)?;
    engine.set_llm_client(Box::new(LargeTestLlm));

    println!("\n--- OPTIMIZED STRESS TEST ---");

    // Ingest the large files
    let now = Instant::now();
    engine.ingest_file("large_ceo_history.txt").await?;
    engine.ingest_file("large_financial_report.txt").await?;
    println!("Ingestion Time (BERT + Embedding): {:.2?}\n", now.elapsed());

    // Perform the retrieval
    let search_now = Instant::now();
    let answer = engine
        .answer("What did Sarah Jenkins approve?", 0.1)
        .await?;
    println!("Total Search Time: {:.2?}", search_now.elapsed());

    println!("\nFinal System Answer:\n{}", answer);
    assert!(answer.contains("SUCCESS"));

    Ok(())
}
