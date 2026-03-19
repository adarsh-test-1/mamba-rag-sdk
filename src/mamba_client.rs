use crate::LlmClient;
use anyhow::{Result, anyhow};
use async_trait::async_trait;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::mamba::{Config, Model, State};
use std::path::PathBuf;
use tokenizers::Tokenizer;

pub struct MambaClient {
    model: Model,
    device: Device,
    tokenizer: Tokenizer,
    config: Config,
}

impl MambaClient {
    pub fn new() -> Result<Self> {
        let device = Device::Cpu;
        let model_dir = PathBuf::from("models/mamba-130m");

        if !model_dir.exists() {
            return Err(anyhow!(
                "Local model directory not found at {:?}. Please ensure weights are moved correctly.",
                model_dir
            ));
        }

        println!("Loading Mamba-130M from local storage...");

        let tokenizer_path = model_dir.join("tokenizer.json");
        let config_path = model_dir.join("config.json");
        let weights_path = model_dir.join("model.safetensors");

        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| anyhow!("Failed to load tokenizer: {}", e))?;

        let config_str = std::fs::read_to_string(config_path)?;
        let config: Config = serde_json::from_str(&config_str)?;

        let vb =
            unsafe { VarBuilder::from_mmaped_safetensors(&[weights_path], DType::F32, &device)? };

        let vb = vb.rename_f(|name| match name {
            "embedding.weight" => "backbone.embeddings.weight".to_string(),
            "norm_f.weight" => "backbone.norm_f.weight".to_string(),
            n if n.starts_with("layers.") => format!("backbone.{}", n),
            _ => name.to_string(),
        });

        let model = Model::new(&config, vb)?;

        Ok(Self {
            model,
            device,
            tokenizer,
            config,
        })
    }
}

#[async_trait]
impl LlmClient for MambaClient {
    async fn generate(&self, prompt: &str) -> Result<String> {
        let tokens = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| anyhow!("Tokenizer error: {}", e))?;
        let tokens = tokens.get_ids().to_vec();

        let mut generated_tokens = Vec::new();
        let max_new_tokens = 50;

        let mut state = State::new(1, &self.config, DType::F32, &self.device)?;

        // Pre-fill state token by token
        let mut last_logits = None;
        for &token in tokens.iter() {
            let input = Tensor::new(&[token], &self.device)?;
            last_logits = Some(self.model.forward(&input, &mut state)?);
        }

        let mut logits = last_logits.ok_or_else(|| anyhow!("Empty prompt"))?;

        for _ in 0..max_new_tokens {
            // Logits are [batch, seq, vocab] -> [1, 1, 50280]
            // We need the [50280] vector for argmax
            let last_logits_vector = logits.reshape(self.config.vocab_size)?;
            let next_token = last_logits_vector.argmax(0)?.to_scalar::<u32>()?;

            if next_token == self.tokenizer.token_to_id("<|endoftext|>").unwrap_or(0) {
                break;
            }

            generated_tokens.push(next_token);

            let input = Tensor::new(&[next_token], &self.device)?;
            logits = self.model.forward(&input, &mut state)?;
        }

        let output = self
            .tokenizer
            .decode(&generated_tokens, true)
            .map_err(|e| anyhow!("Decoder error: {}", e))?;

        Ok(output)
    }
}
