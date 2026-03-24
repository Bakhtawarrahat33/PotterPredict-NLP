# PotterPredict-NLP 🪄

A Machine Learning project that utilizes **LSTMs** and **GPT-2** to predict and generate text based on the Harry Potter book series. This project demonstrates text preprocessing, tokenization, and sequence modeling.

## 🚀 Project Overview
This repository contains a complete pipeline for training a language model on the magical corpus of J.K. Rowling. It explores two different approaches:
1. **LSTM (Long Short-Term Memory):** A custom-trained recurrent neural network for character/word-level prediction.
2. **GPT-2:** Fine-tuning or inference using transformer-based architecture for more coherent story generation.

## 🛠️ Tech Stack
- **Language:** Python 3.x
- **Deep Learning:** Keras / TensorFlow
- **NLP Tools:** NLTK, Pickle (for tokenization)
- **Dataset:** Text corpus of all 7 Harry Potter books.

## 📁 File Structure
- `train_lstm.py`: Script to train the LSTM model.
- `prepare_lstm_data.py`: Preprocessing and cleaning the raw text.
- `harry_potter_lstm.keras`: The saved trained model.
- `run_gpt2.py`: Inference script for transformer-based generation.
- `data/`: Folder containing the text sources.

## 📖 How to Run
1. Clone the repository:
   ```bash
   git clone [https://github.com/Bakhtawarrahat33/PotterPredict-NLP.git](https://github.com/Bakhtawarrahat33/PotterPredict-NLP.git)# PotterPredict-NLP
"A transformer-based NLP model trained on the Harry Potter series to perform next-sentence prediction and stylistic text generation using Sentence Transformers and PyTorch/TensorFlow."
