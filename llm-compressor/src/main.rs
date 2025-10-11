use anyhow::{Error as E, Result};
use candle_core::{Device, Tensor, IndexOp};
use candle_nn::{ops, VarBuilder};
use candle_transformers::models::llama2_c;
use hf_hub::{api::sync::Api, Repo, RepoType};
use tokenizers::Tokenizer;

fn main() -> Result<()> {
    println!("--- Candle Token Probability Demo (LLaMA2-C) ---");

    // 1. Setup device
    let device = Device::cuda_if_available(0).unwrap_or(Device::Cpu);
    println!("Using device: {:?}", device);

    // 2. Choose the model and revision
    let model_id = "lmz/candle-llama2-c-240k".to_string(); // ✅ supported model
    let revision = "main".to_string();

    // 3. Download model files from Hugging Face Hub
    let api = Api::new()?;
    let repo = api.repo(Repo::with_revision(model_id, RepoType::Model, revision));
    let tokenizer_filename = repo.get("tokenizer.json")?;
    let config_filename = repo.get("config.json")?;
    let weights_filename = repo.get("model.safetensors")?; // or "model.safetensors.index.json" if sharded

    println!("Model files downloaded successfully.");

    // 4. Load Tokenizer and Config
    let tokenizer = Tokenizer::from_file(tokenizer_filename).map_err(E::msg)?;
    let config_str = std::fs::read_to_string(config_filename)?;
    let config: llama2_c::Config = llama2_c::Config::tiny_260k();
    println!("Config loaded: {:?}", config);

    // 5. Build Model
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&[weights_filename], candle_core::DType::F16, &device)?
    };

    let mut cache = llama2_c::Cache::new(false, &config, vb.clone())?;

    let model = llama2_c::Llama::load(vb, config)?;
    println!("Model loaded successfully.");

    // 6. Encode prompt
    let prompt = "Once upon a time";
    println!("\nPrompt: '{}'", prompt);

    let tokens = tokenizer.encode(prompt, true).map_err(E::msg)?;
    let token_ids = tokens.get_ids();
    let input_tensor = Tensor::new(token_ids, &device)?.unsqueeze(0)?; // [1, seq_len]


    // 7. Forward pass
    let logits = model.forward(&input_tensor, 0, &mut cache)?;
    println!("Logits shape: {:?}", logits.dims());

    // 8. Take logits for the next token (last position)
    let logits_for_last_token = logits.i((0, logits.dim(1)? - 1, ..))?;

    // 9. Convert to probabilities
    let probs = ops::softmax(&logits_for_last_token, 0)?;
    let probs_vec: Vec<f32> = probs.to_vec1()?;

    // 10. Get top 10 tokens
    let vocab_size = tokenizer.get_vocab_size(true);
    let mut token_probs = Vec::with_capacity(vocab_size);
    for i in 0..vocab_size {
        if let Ok(token_str) = tokenizer.decode(&[i as u32], false) {
            token_probs.push((token_str, probs_vec[i]));
        }
    }
    token_probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    println!("\n--- Top 10 Next Tokens ---");
    for (tok, p) in token_probs.iter().take(10) {
        println!("Token: {:<10} | {:.2}%", format!("'{}'", tok), p * 100.0);
    }

    // Optional: probability of a specific token
    if let Some(tid) = tokenizer.token_to_id(" a") {
        println!("\nProbability of ' a': {:.2}%", probs_vec[tid as usize] * 100.0);
    }

    Ok(())
}
