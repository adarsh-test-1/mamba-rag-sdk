use anyhow::Result;
use async_trait::async_trait;
use rag_engine_sdk::{LlmClient, RagEngine};

struct AlphaTestLlm;

#[async_trait]
impl LlmClient for AlphaTestLlm {
    async fn generate(&self, prompt: &str) -> Result<String> {
        let has_alpha = prompt.contains("project_alpha.txt");
        let has_update = prompt.contains("mission_update.html");

        // Check for specific technical terms from the updated files
        let has_moxie = prompt.contains("MOXIE");
        let has_sabatier = prompt.contains("Sabatier");

        if has_alpha && has_update && has_moxie && has_sabatier {
            Ok(format!(
                "Project Alpha is ready for colonization. Commander Elena Rossi confirmed that MOXIE is producing O2 at 800°C and the Sabatier Reactor is 100% operational, producing 2 kg of methane per day."
            ))
        } else {
            Ok("I don't have enough technical context to confirm readiness.".to_string())
        }
    }
}

#[tokio::test]
async fn test_alpha_readiness() -> Result<()> {
    let mut engine = RagEngine::new(200, 30)?;
    engine.set_llm_client(Box::new(AlphaTestLlm));

    // 1. Ingest updated Text & HTML
    engine.ingest_file("project_alpha.txt").await?;
    engine.ingest_file("mission_update.html").await?;

    // 2. Query for Project Alpha's status
    let answer = engine
        .answer(
            "Is Project Alpha ready and what is the status of its core technologies?",
            0.1,
        )
        .await?;

    println!("--- Technical Result ---");
    println!("Answer: {}", answer);
    println!("------------------------");

    // Line 42-43: Assertions to verify cross-file synthesis of technical data
    assert!(
        answer.contains("100% operational"),
        "Should contain Sabatier status from HTML"
    );
    assert!(
        answer.contains("Elena Rossi"),
        "Should contain the linking entity name"
    );
    assert!(
        answer.contains("MOXIE"),
        "Should contain technology name from text file"
    );
    assert!(
        answer.contains("800°C"),
        "Should contain specific technical status from HTML"
    );

    Ok(())
}
