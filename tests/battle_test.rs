use anyhow::Result;
use async_trait::async_trait;
use rag_engine_sdk::{LlmClient, RagEngine};

struct BattleTestLlm;

#[async_trait]
impl LlmClient for BattleTestLlm {
    async fn generate(&self, prompt: &str) -> Result<String> {
        let question = prompt.split("Question:").last().unwrap_or("");

        // CITATION CHECK: Does the prompt include the Source?
        if !prompt.contains("Source: knowledge.txt") {
            return Ok("FAIL: No citation found in prompt".to_string());
        }

        if question.contains("headquarters") && prompt.contains("Triton") {
            Ok("The headquarters are on Triton.".to_string())
        } else {
            Ok("I don't know.".to_string())
        }
    }
}

#[tokio::test]
async fn test_advanced_features() -> Result<()> {
    let mut engine = RagEngine::new(150, 20)?;
    engine.set_llm_client(Box::new(BattleTestLlm));

    // 1. Ingest with Source (Citations)
    engine.ingest_file("knowledge.txt").await?;

    // 2. Test HNSW Search & Citation
    let results = engine.retrieve("Where is the headquarters?", 3).await?;
    for (score, chunk) in &results {
        println!("DEBUG: Found chunk with score {}: {}", score, chunk.content);
    }

    let answer = engine.answer("Where is the headquarters?", 0.1).await?;
    assert!(answer.contains("Triton"));
    println!("Advanced Answer: {}", answer);

    // 3. Test GUARDRAIL (High threshold for unknown topic)
    let unknown_answer = engine
        .answer("What is the price of a Tesla in 2042?", 0.9)
        .await?;
    assert!(unknown_answer.contains("verified information"));
    println!("Guardrail triggered: {}", unknown_answer);

    Ok(())
}
