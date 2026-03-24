from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
import math

# 1. Load Pre-trained GPT-2
print("Loading GPT-2 (this might download ~500MB)...")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")

def generate_gpt2(prompt, max_new_tokens=20):
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs, 
        max_new_tokens=max_new_tokens, 
        do_sample=True,   # Adds creativity
        temperature=0.7,  # Controls randomness
        top_k=50          # Limits to top 50 words (better coherence)
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def calculate_perplexity(text):
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
    loss = outputs.loss
    return math.exp(loss.item())

# --- Run the Comparison ---
print("\n" + "="*30)
print("     GPT-2 RESULTS")
print("="*30)

# A. Generation
prompt = "Harry Potter pointed his wand"
print(f"\nPrompt: {prompt}")
print(f"Generated: {generate_gpt2(prompt)}")

# B. Perplexity (Evaluation Metric)
# Lower is better!
test_text = "Harry Potter was a wizard who lived in the cupboard under the stairs."
ppl = calculate_perplexity(test_text)
print("\n--- Evaluation Metric ---")
print(f"Test Sentence: '{test_text}'")
print(f"GPT-2 Perplexity Score: {ppl:.2f}")
print("(Note: A score under 50 is excellent. LSTMs often score >100.)")