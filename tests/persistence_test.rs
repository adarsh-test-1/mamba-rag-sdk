use anyhow::Result;
use rag_engine_sdk::RagEngine;

#[tokio::test]
async fn test_persistence_flow() -> Result<()> {
    let storage_path = "test_engine_state.bin";

    {
        // 1. Create engine and ingest data
        let engine = RagEngine::new(100, 10)?;
        engine
            .ingest("The secret code is 12345.", "doc1.txt")
            .await?;

        // 2. Save state
        engine.save(storage_path)?;
        println!("State saved to {}", storage_path);
    }

    {
        // 3. Create NEW engine and load state
        let engine = RagEngine::new(100, 10)?;
        engine.load(storage_path)?;
        println!("State loaded from {}", storage_path);

        // 4. Verify retrieval still works
        let results = engine.retrieve("What is the secret code?", 1).await?;
        assert!(!results.is_empty());
        assert!(results[0].1.content.contains("12345"));
        println!("Verified: Retrieval works after loading state.");
    }

    // Cleanup
    let _ = std::fs::remove_file(storage_path);
    Ok(())
}
