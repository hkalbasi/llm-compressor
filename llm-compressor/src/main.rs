use anyhow::{Error as E, Result};
use candle_core::{Device, IndexOp, Tensor};
use candle_nn::{ops, VarBuilder};
use candle_transformers::models::phi;
use hf_hub::{api::sync::Api, Repo, RepoType};
use tokenizers::Tokenizer;

fn main() -> Result<()> {
    println!("--- Candle Token Probability Demo ---");

    // 1. Setup: Device and Model/Tokenizer identifiers
    let device = Device::cuda_if_available(0).unwrap_or(Device::Cpu);
    println!("Using device: {:?}", device);

    let model_id = "roneneldan/TinyStories-3M".to_string();
    let revision = "main".to_string();

    // 2. Download model files from Hugging Face Hub
    let api = Api::new()?;
    let repo = api.repo(Repo::with_revision(model_id, RepoType::Model, revision));
    let tokenizer_filename = repo.get("tokenizer.json")?;
    let config_filename = repo.get("config.json")?;
    let weights_filename = repo.get("pytorch_model.bin")?;

    println!("Model files downloaded successfully.");

    // 3. Load Tokenizer and Model Configuration
    let mut tokenizer = Tokenizer::from_file(tokenizer_filename).map_err(E::msg)?;
    let config_str = std::fs::read_to_string(config_filename)?;
    println!("{config_str}");
    let config: phi::Config = serde_json::from_str(&config_str)?;

    // 4. Load the Model
    let vb =
        unsafe { VarBuilder::from_mmaped_safetensors(&[weights_filename], candle_core::DType::F32, &device)? };
    let mut model = phi::Model::new(&config, vb)?;
    println!("Model loaded successfully.");

    // 5. Prepare the input text
    let prompt = "Once upon a time";
    println!("\nInput prompt: '{}'", prompt);

    let tokens = tokenizer.encode(prompt, true).map_err(E::msg)?;
    let token_ids = tokens.get_ids();
    let input_tensor = Tensor::new(token_ids, &device)?.unsqueeze(0)?;

    // 6. Run Inference to get Logits
    // The output `logits` tensor has the shape [batch_size, sequence_length, vocab_size]
    let logits = model.forward(&input_tensor)?;
    println!("Logits tensor shape: {:?}", logits.dims());

    // 7. Isolate the logits for the *next* token prediction
    // We only care about the logits for the last token in the sequence
    let logits_for_last_token = logits.i((0, logits.dim(1)? - 1, ..))?; // Shape: [vocab_size]

    // 8. Convert Logits to Probabilities using Softmax
    // The softmax function converts the raw scores (logits) into a probability distribution.
    let probabilities = ops::softmax(&logits_for_last_token, 0)?;

    // 9. Get the results back from the device (e.g., GPU) to the CPU
    let probs_vec: Vec<f32> = probabilities.to_vec1()?;

    // 10. Decode and Display the Top N Probabilities
    let vocab_size = tokenizer.get_vocab_size(true);
    let mut token_probs: Vec<(String, f32)> = Vec::with_capacity(vocab_size);

    for i in 0..vocab_size {
        // Use `decode` with `skip_special_tokens = false` to see all tokens including spaces
        if let Some(token_str) = tokenizer.decode(&[i as u32], false).ok() {
            token_probs.push((token_str, probs_vec[i]));
        }
    }

    // Sort by probability in descending order
    token_probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    // Display the top 10 most likely tokens
    println!("\n--- Top 10 Most Likely Next Tokens ---");
    for (token, prob) in token_probs.iter().take(10) {
        // The {:<15} formatting aligns the text for better readability
        println!("Token: {:<15} | Probability: {:.2}%", format!("'{}'", token), prob * 100.0);
    }
    
    // You can also access the probability of a *specific* token
    if let Some(token_id) = tokenizer.token_to_id(" a") {
        println!("\nProbability of token ' a' is: {:.2}%", probs_vec[token_id as usize] * 100.0);
    }


    Ok(())
}