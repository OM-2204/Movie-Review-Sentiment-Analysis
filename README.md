# 🎬 IMDB Movie Review Sentiment Analysis — Simple RNN

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-orange?logo=tensorflow)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20App-red?logo=streamlit)](https://movie-review-sentiment-analysis-hek4p9wqyxacaqmwjtzekw.streamlit.app/)
[![NLP](https://img.shields.io/badge/NLP-Sentiment%20Analysis-purple)](https://en.wikipedia.org/wiki/Sentiment_analysis)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> **Classify IMDB movie reviews as Positive or Negative using a Simple Recurrent Neural Network (RNN) built with TensorFlow/Keras — featuring an Embedding layer for word representation and deployed as an interactive Streamlit web application.**

🔗 **Live Demo:** [Try the App Here](https://movie-review-sentiment-analysis-hek4p9wqyxacaqmwjtzekw.streamlit.app/)

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Problem Statement](#-problem-statement)
- [Dataset](#-dataset)
- [Tech Stack](#-tech-stack)
- [Project Architecture](#-project-architecture)
- [Model Architecture](#-model-architecture)
- [Text Preprocessing Pipeline](#-text-preprocessing-pipeline)
- [Repository Structure](#-repository-structure)
- [How to Run Locally](#-how-to-run-locally)
- [Streamlit Web App](#-streamlit-web-app)
- [Training Results](#-training-results)
- [Key Learnings](#-key-learnings)

---

## 🔍 Project Overview

Sentiment analysis is one of the most practical applications of Natural Language Processing (NLP). This project builds an **end-to-end deep learning NLP pipeline** that:

1. Accepts a raw movie review text as input
2. Tokenizes and maps words to integer indices using the IMDB word index
3. Pads the sequence to a fixed length of 500 tokens
4. Passes the sequence through a trained **Simple RNN** with an Embedding layer
5. Outputs a **sentiment score** (0 to 1) and a plain-English verdict — **Positive** or **Negative**

---

## 🎯 Problem Statement

**Binary Text Classification:** Given a movie review in natural language, predict whether the sentiment expressed is positive or negative.

| Label | Meaning |
|---|---|
| `1` (Positive) | Prediction score ≥ 0.5 |
| `0` (Negative) | Prediction score < 0.5 |

---

## 📊 Dataset

**Source:** [IMDB Movie Reviews Dataset](https://keras.io/api/datasets/imdb/) — built into `tensorflow.keras.datasets`

| Property | Details |
|---|---|
| Total Reviews | 50,000 |
| Training Samples | 25,000 |
| Test Samples | 25,000 |
| Vocabulary Size | Top 10,000 most frequent words |
| Max Sequence Length | 500 tokens (padded/truncated) |
| Class Balance | 50% Positive / 50% Negative |
| Domain | Movie Reviews (English) |

Reviews are pre-tokenized as integer sequences. Each integer maps to a word in the IMDB word index dictionary. The `reverse_word_index` is used to decode integer sequences back to readable text during inference.

---

## 🛠 Tech Stack

| Tool / Library | Purpose |
|---|---|
| **Python 3.11** | Core programming language |
| **TensorFlow 2.21 / Keras** | Building, training, and saving the RNN model |
| **NumPy** | Numerical operations and array handling |
| **Streamlit** | Interactive web application for live predictions |
| **Keras Preprocessing** | Sequence padding (`pad_sequences`) |

---

## 🏗 Project Architecture

```
Raw Text Input (Movie Review)
         │
         ▼
Text Preprocessing
  ├─ Lowercase & split into words
  ├─ Map each word → integer index (IMDB word_index)
  ├─ Handle unknown words → index 2 (OOV token)
  └─ Pad/truncate sequence → fixed length of 500
         │
         ▼
Simple RNN Model (TensorFlow/Keras)
  ├─ Embedding Layer   → (10000 vocab, 128 dims)
  ├─ SimpleRNN Layer   → 128 units, ReLU activation
  └─ Dense Output      → 1 unit, Sigmoid activation
         │
         ▼
Prediction Score (0.0 – 1.0)
  ├─ Score ≥ 0.5  →  ✅ Positive Sentiment
  └─ Score < 0.5  →  ❌ Negative Sentiment
         │
         ▼
Streamlit Web App
  └─ User types review → Live prediction displayed
```

---

## 🧬 Model Architecture

Built using TensorFlow/Keras Sequential API with **1,313,025 total trainable parameters**:

| Layer | Output Shape | Parameters | Notes |
|---|---|---|---|
| `Embedding` | (None, 500, 128) | 1,280,000 | Maps 10,000 vocab words to 128-dim dense vectors |
| `SimpleRNN` | (None, 128) | 32,896 | Recurrent layer with ReLU, processes sequences |
| `Dense` | (None, 1) | 129 | Sigmoid output for binary classification |

**Training Configuration:**

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Loss Function | Binary Crossentropy |
| Metric | Accuracy |
| Epochs | 10 (max) |
| Batch Size | 32 |
| Validation Split | 20% |
| Early Stopping | `patience=5`, monitor `val_loss`, restore best weights |

---

## 🔄 Text Preprocessing Pipeline

The same preprocessing is applied consistently during both training and inference:

**Step 1 — Tokenization**
```python
words = text.lower().split()
```

**Step 2 — Integer Encoding**
```python
# Map each word to its IMDB index; unknown words get index 2 (OOV)
encoded_review = [word_index.get(word, 2) + 3 for word in words]
# +3 accounts for reserved IMDB indices: <pad>=0, <start>=1, <unk>=2
```

**Step 3 — Sequence Padding**
```python
# Pad or truncate to uniform length of 500
padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
```

**Step 4 — Prediction**
```python
prediction = model.predict(padded_review)
sentiment = 'Positive' if prediction[0][0] >= 0.5 else 'Negative'
```

---

## 📁 Repository Structure

```
Simple-RNN-IMDB/
│
├── main.py                  # Streamlit web application (UI + inference logic)
├── simplernn.ipynb          # Model training notebook (data loading, model building, training)
├── prediction.ipynb         # Standalone inference notebook with example predictions
│
├── simplernn_imdb.h5        # Saved trained RNN model (HDF5 format)
│
├── requirements.txt         # Python dependencies
└── README.md
```

---

## 🚀 How to Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/Simple-RNN-IMDB.git
cd Simple-RNN-IMDB
```

### 2. Create a Virtual Environment (recommended)
```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit App
```bash
streamlit run main.py
```

The app will open at `http://localhost:8501`

---

## 🌐 Streamlit Web App

🔗 **Live App:** [https://movie-review-sentiment-analysis-hek4p9wqyxacaqmwjtzekw.streamlit.app/](https://movie-review-sentiment-analysis-hek4p9wqyxacaqmwjtzekw.streamlit.app/)

The deployed app provides a simple and intuitive interface:

**Input:**
- A text area where the user types any movie review in natural language

**Output (on clicking "Classify"):**
- `Sentiment:` Positive or Negative
- `Prediction Score:` a float between 0.0000 and 1.0000 representing model confidence

**Example:**
> Input: *"This movie was fantastic! The acting was great and the plot was thrilling."*
> Output: Sentiment: **Positive** | Score: **0.6319**

---

## 📈 Training Results

The model was trained for 8 epochs (stopped early by `EarlyStopping` with `patience=5`):

| Epoch | Train Accuracy | Val Accuracy | Val Loss |
|---|---|---|---|
| 1 | 62.6% | 71.4% | 0.5523 |
| 3 | 80.6% | 76.7% | 0.5026 ✅ Best |
| 5 | 84.1% | 73.4% | 0.5368 |
| 8 | 82.6% | 64.7% | 0.6468 |

> The best weights from **Epoch 3** (lowest `val_loss = 0.5026`, `val_accuracy = 76.7%`) were restored automatically by the `EarlyStopping` callback and saved as `simplernn_imdb.h5`.

**Note:** Simple RNNs are known to struggle with long-range dependencies due to the vanishing gradient problem. The validation accuracy plateau observed here is expected behavior — this is precisely the limitation that motivated the development of LSTM and GRU architectures.

---

## 💡 Key Learnings

- **Recurrent Neural Networks for NLP:** Learned how SimpleRNN processes sequential text data by maintaining a hidden state across time steps, making it suitable for sentiment classification
- **Word Embeddings:** Used Keras `Embedding` layer to convert integer-encoded words into dense 128-dimensional vectors, learning semantic word representations during training
- **Sequence Padding:** Applied `pad_sequences` with `maxlen=500` to standardize variable-length reviews into fixed-size inputs for the model
- **OOV Token Handling:** Implemented out-of-vocabulary (OOV) word handling by mapping unknown words to index 2 with the correct `+3` offset for IMDB's reserved indices
- **Early Stopping:** Used `EarlyStopping` callback with `restore_best_weights=True` to prevent overfitting and automatically save the best model checkpoint
- **Model Persistence:** Saved the trained model in `.h5` format and loaded it in a separate inference script — a key pattern for production deployment
- **Streamlit Deployment:** Translated a Jupyter notebook pipeline into a live, interactive NLP web application

---

## 🤝 Connect

If you found this project useful, feel free to ⭐ star the repo!

---

*Built with ❤️ using TensorFlow, Keras, and Streamlit*