import os
import ssl
import string

# --- 1. Robust NLTK Setup ---
# This block handles the "SSL: CERTIFICATE_VERIFY_FAILED" error common on Windows
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Try to setup NLTK, but prepare a backup plan if it fails
NLTK_AVAILABLE = False
try:
    import nltk
    from nltk.tokenize import word_tokenize
    print("Attempting to download NLTK data...")
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True) # Essential for newer versions
    
    # Test if it works
    word_tokenize("Test sentence.")
    NLTK_AVAILABLE = True
    print("NLTK Tokenizer is ready.")
except Exception as e:
    print(f"Warning: NLTK failed to load ({e}). Using simple fallback mode.")
    NLTK_AVAILABLE = False

# --- 2. Cleaning Functions ---

def clean_text_fallback(text):
    """
    Simple cleaning if NLTK is broken.
    Uses basic Python string splitting.
    """
    # 1. Lowercase
    text = text.lower()
    
    # 2. Handle specific punctuation
    for char in ['“', '”', '’', '—', '.', ',', '!', '?', ';', ':']:
        text = text.replace(char, f" {char} ") # Add space around punctuation
    
    # 3. Split by whitespace
    return text.split()

def clean_text_nltk(text):
    """
    Advanced cleaning using NLTK.
    """
    # Fix smart quotes
    text = text.replace("“", '"').replace("”", '"').replace("’", "'")
    text = text.replace("\n", " ") 
    
    try:
        tokens = word_tokenize(text)
    except LookupError:
        # If download failed mid-way, fall back
        return clean_text_fallback(text)
    
    clean_tokens = []
    for w in tokens:
        w = w.lower()
        if w.isalnum() or w in ['.', ',', '!', '?', ';', ':', '"', "'", '-']:
            clean_tokens.append(w)
    return clean_tokens

# --- 3. Main Execution ---
if __name__ == "__main__":
    base_folder = "data"
    all_tokens = []
    found_files = 0
    
    print(f"\nScanning '{base_folder}' for books...")

    # Recursive search
    for root, dirs, files in os.walk(base_folder):
        for filename in files:
            if filename.endswith(".txt"):
                found_files += 1
                filepath = os.path.join(root, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                        raw_text = f.read()
                    
                    if len(raw_text) > 100:
                        # CHOOSE STRATEGY
                        if NLTK_AVAILABLE:
                            file_tokens = clean_text_nltk(raw_text)
                        else:
                            file_tokens = clean_text_fallback(raw_text)
                            
                        all_tokens.extend(file_tokens)
                        print(f"   -> Read: {filename} ({len(file_tokens)} tokens)")
                    else:
                        print(f"   -> Skipped (Too small): {filename}")
                        
                except Exception as e:
                    print(f"   -> Error reading {filename}: {e}")

    # --- Summary & Save ---
    if found_files == 0:
        print("\n[CRITICAL ERROR] No .txt files found!")
        print(f"Please ensure your files are inside: {os.path.abspath(base_folder)}")
    elif len(all_tokens) == 0:
        print("\n[CRITICAL ERROR] Files found but NO tokens extracted.")
        print("This shouldn't happen with the fallback mode. Check if files are empty.")
    else:
        output_filename = "lstm_corpus.txt"
        with open(output_filename, "w", encoding="utf-8") as f:
            f.write(" ".join(all_tokens))
            
        print(f"\nSUCCESS! Saved {len(all_tokens)} tokens to '{output_filename}'.")
        print("You can now run 'python train_lstm.py'")