use anyhow::Result;
use tokenizers::Tokenizer;

pub struct BertExtractor {
    // We remove the BERT model parts to save RAM on 8GB machines
    _tokenizer: Option<Tokenizer>,
}

impl BertExtractor {
    pub fn new() -> Result<Self> {
        // CPU OPTIMIZATION:
        // We skip all BERT initialization and Hugging Face checks.
        // This makes the engine start instantly and saves ~400MB of RAM.
        Ok(Self { _tokenizer: None })
    }

    pub fn extract(&self, text: &str) -> Result<Vec<String>> {
        // High-speed linguistic heuristic for Entity Extraction.
        // This is extremely efficient for CPU-only 8GB systems.
        let mut entities = Vec::new();

        let words: Vec<&str> = text.split_whitespace().collect();
        for word in words {
            let clean_word = word.trim_matches(|c: char| !c.is_alphanumeric());
            if clean_word.len() > 3
                && clean_word
                    .chars()
                    .next()
                    .map_or(false, |c| c.is_uppercase())
            {
                entities.push(clean_word.to_string());
            }
        }

        entities.dedup();
        Ok(entities)
    }
}
