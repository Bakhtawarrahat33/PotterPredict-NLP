import tensorflow as tf
import numpy as np
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences

# 1. Load the saved model and tokenizer
print("Loading model...")
model = tf.keras.models.load_model("harry_potter_lstm.keras")
with open('tokenizer.pickle', 'rb') as handle:
    tokenizer = pickle.load(handle)

# 2. Text Generation Function
def generate_text(seed_text, next_words, max_sequence_len):
    for _ in range(next_words):
        # Convert text to numbers
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list], maxlen=max_sequence_len, padding='pre')
        
        # Predict the next word (getting the index with highest probability)
        predicted = np.argmax(model.predict(token_list, verbose=0), axis=-1)
        
        # Convert number back to word
        output_word = ""
        for word, index in tokenizer.word_index.items():
            if index == predicted:
                output_word = word
                break
        seed_text += " " + output_word
    return seed_text

# 3. Run Examples
print("\n--- LSTM GENERATED TEXT ---")
print(generate_text("Harry looked at", 10, 50))
print(generate_text("Voldemort raised his wand and", 10, 50))
print(generate_text("Hermione said that", 10, 50))