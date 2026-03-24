import numpy as np
import tensorflow as tf
import os
import sys
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
import pickle

# --- Configuration ---
FILE_PATH = "lstm_corpus.txt"
SEQUENCE_LENGTH = 50
MAX_WORDS = 10000
EPOCHS = 10 

# --- Safety Check ---
if not os.path.exists(FILE_PATH):
    print(f"[ERROR] Could not find {FILE_PATH}.")
    print("Please run prepare_lstm_data.py first!")
    sys.exit()

with open(FILE_PATH, 'r', encoding='utf-8') as f:
    text = f.read()

tokens = text.split(" ")
print(f"Loaded {len(tokens)} words from corpus.")

if len(tokens) < SEQUENCE_LENGTH + 1:
    print("[ERROR] Not enough data to train!")
    sys.exit()

# --- 1. Tokenization ---
print("Tokenizing...")
tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts([text])
total_words = len(tokenizer.word_index) + 1
print(f"Vocabulary size: {total_words}")

# --- 2. Create Sequences ---
print("Creating sequences...")
input_sequences = []
# Limit to 100k sequences for speed
limit = 100000 
for i in range(SEQUENCE_LENGTH, min(len(tokens), limit)):
    seq = tokens[i-SEQUENCE_LENGTH : i+1]
    input_sequences.append(seq)

print(f"Converting {len(input_sequences)} sequences to numbers...")
# Convert text lists to number lists
input_sequences = tokenizer.texts_to_sequences([" ".join(seq) for seq in input_sequences])


# This prevents the "ragged array" error
input_sequences = pad_sequences(input_sequences, maxlen=SEQUENCE_LENGTH+1, padding='pre')

# Now it is safe to convert to numpy array
input_sequences = np.array(input_sequences)

# Split into X (Input) and y (Target)
X, y = input_sequences[:,:-1], input_sequences[:,-1]

print(f"Training Data Shape: {X.shape}")

# --- 3. Build & Train Model ---
print("Building Model...")
model = Sequential([
    Embedding(total_words, 100, input_length=SEQUENCE_LENGTH),
    LSTM(150),
    Dense(total_words, activation='softmax') #Converts the output into probabilities.
])
#his is the math formula the model uses to calculate how wrong it is.
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])#optimizer='adam': The algorithm that updates the brain's weights to reduce the error.
print("Starting Training...")
model.fit(X, y, epochs=EPOCHS, verbose=1)

print("Saving model...")
model.save("harry_potter_lstm.keras")
with open('tokenizer.pickle', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
print("Done!")