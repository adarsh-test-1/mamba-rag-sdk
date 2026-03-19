use anyhow::Result;
use async_trait::async_trait;
use rag_engine_sdk::{LlmClient, RagEngine};

struct GraphTestLlm;

#[async_trait]
impl LlmClient for GraphTestLlm {
    async fn generate(&self, prompt: &str) -> Result<String> {
        // Does the prompt contain both sources?
        let has_ceo = prompt.contains("ceo.txt");
        let has_budget = prompt.contains("budget.txt");

        if has_ceo && has_budget {
            Ok("The CEO is Sarah Jenkins, and she approved the 2042 budget for deep space exploration.".to_string())
        } else if has_ceo {
            Ok("The CEO is Sarah Jenkins, but I don't know what she approved.".to_string())
        } else {
            Ok("I don't know who the CEO is.".to_string())
        }
    }
}

#[tokio::test]
async fn test_graph_rag_link() -> Result<()> {
    let mut engine = RagEngine::new(100, 10)?;
    engine.set_llm_client(Box::new(GraphTestLlm));

    // Ingest two separate files
    engine.ingest_file("ceo.txt").await?;
    engine.ingest_file("budget.txt").await?;

    // Query specifically for the CEO's decision
    // HNSW alone might find Page 1 (CEO is Sarah)
    // Graph should link "Sarah Jenkins" -> Page 100 (Sarah approved budget)
    let answer = engine.answer("What did the CEO approve?", 0.1).await?;

    println!("GraphRAG Answer: {}", answer);

    // The test passes if the LLM was given BOTH contexts
    assert!(answer.contains("Sarah Jenkins"));
    assert!(answer.contains("2042 budget"));

    Ok(())
}
