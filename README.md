# Question Similarity Modeling using Deep Learning

A **STAT 653 — Statistical Natural Language Processing** course project for the **Master of Science in Statistics (Data Science)** program at **California State University, East Bay (CSUEB)**.

This repository implements a deep learning system that predicts whether two natural-language questions are semantically duplicate, using the [Quora Question Pairs](https://www.kaggle.com/c/quora-question-pairs) dataset. The project covers the full NLP pipeline—from text preprocessing and feature engineering through model training—and includes a **Streamlit** web application for interactive inference.

---

## Problem Statement

Online Q&A platforms such as Quora receive millions of questions. Similar questions asked by different users create redundancy, scatter answers across threads, and hurt search quality. The goal of this project is to learn a model that estimates whether two questions have essentially the same meaning, so duplicates can be detected automatically.

---

## Dataset

| Field | Description |
|-------|-------------|
| `question1`, `question2` | Full text of each question pair |
| `is_duplicate` | Target label: `1` if the questions are duplicates, `0` otherwise |

- **Training data:** [Quora Question Pairs on Kaggle](https://www.kaggle.com/c/quora-question-pairs/data)
- **Pre-trained embeddings:** [GloVe 840B, 300d](https://nlp.stanford.edu/projects/glove/)

---

## Approach

### 1. Text preprocessing

Questions are normalized before modeling:

- Lowercasing and contraction expansion (e.g., *don't* → *do not*)
- Removal of URLs, HTML tags, special characters, and extra whitespace
- Unicode normalization to ASCII where possible

### 2. Feature engineering

- **Tokenization:** Text is mapped to integer sequences with a Keras `Tokenizer`
- **Padding:** Sequences are padded/truncated to a fixed length (`max_seq_len = 60`)
- **Word embeddings:** GloVe vectors provide dense semantic representations
- **Graph features** (training notebook): Adjacency-based features derived from how questions co-occur in the dataset (`q1_freq`, `q2_freq`, `q1_q2_intersect`)

### 3. Model architecture

**Training notebook (`lstm-quora.ipynb`):**

- Shared frozen GloVe embedding layer
- Shared LSTM encoder (200 units)
- Graph-feature branch (dense layer)
- Concatenated representation → batch normalization → dense layers → sigmoid output

**Deployment model (`model_utils.py`):**

- Siamese-style architecture with two sequence inputs
- Shared embedding + LSTM (64 units) + global average pooling
- Concatenation of both encodings and their absolute difference
- Dense layers with dropout → sigmoid duplicate probability

The deployment model is a streamlined version suitable for local inference without graph features.

### 4. Training details

- **Loss:** Binary cross-entropy
- **Optimizer:** NAdam
- **Class weighting** to handle label imbalance
- **Callbacks:** Early stopping and model checkpointing on validation loss

---

## Results

On a held-out validation split:

| Metric | Value |
|--------|-------|
| Validation accuracy | ~**87%** |
| Validation loss | ~**0.21** |

See `Question Similarity Modeling using Deep Learning.pdf` for the full project report, methodology, and discussion.

---

## Project structure

```
.
├── app.py                                              # Streamlit web application
├── model_utils.py                                      # Deployment model definition and loader
├── lstm-quora.ipynb                                    # Training pipeline (Kaggle notebook)
├── requirements.txt                                    # Python dependencies
├── Question Similarity Modeling using Deep Learning.pdf # Course project report
├── best_model.keras                                    # Trained model weights (not in repo — see below)
└── tokenizer.pkl                                       # Fitted tokenizer (not in repo — see below)
```

---

## Getting started

### Prerequisites

- Python 3.10 or 3.11 recommended
- pip

### Installation

```bash
git clone https://github.com/akhil-sachar/Question-Similarity-Modeling-using-Deep-Learning.git
cd Question-Similarity-Modeling-using-Deep-Learning

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

For the training notebook, download NLTK stopwords once:

```python
import nltk
nltk.download("stopwords")
```

### Model artifacts

The trained weights and tokenizer are **not committed to Git** because of file size. Place these files in the project root before running the app:

| File | Purpose |
|------|---------|
| `best_model.keras` | Saved model weights for the deployment architecture |
| `tokenizer.pkl` | Pickled Keras `Tokenizer` fitted on the training corpus |

These can be exported after training or obtained from the project author.

### Run the web app

```bash
streamlit run app.py
```

Open the URL shown in the terminal (typically `http://localhost:8501`), enter two questions, adjust the duplicate threshold if desired, and click **Check Duplicate**.

### Retrain the model

1. Open `lstm-quora.ipynb` on [Kaggle](https://www.kaggle.com/) (or locally with the dataset and GloVe files).
2. Attach the Quora Question Pairs dataset and GloVe 840B embeddings.
3. Run all cells to preprocess data, train the LSTM model, and save checkpoints.

---

## Web application

The Streamlit app provides:

- Two text inputs for question pairs
- An adjustable duplicate probability threshold (default: 0.5)
- A duplicate probability score with a visual progress bar
- A clear duplicate / not-duplicate verdict

---

## Technologies used

- **Python**
- **TensorFlow / Keras** — deep learning and sequence modeling
- **Streamlit** — interactive web interface
- **scikit-learn, pandas, NumPy** — data processing and feature scaling
- **NLTK** — optional stopword removal and stemming in the notebook
- **GloVe** — pre-trained word embeddings

---

## Future work

- Transformer-based models (e.g., BERT) for stronger semantic similarity
- Better handling of long-range dependencies and out-of-vocabulary terms
- End-to-end export pipeline from notebook training weights to deployment artifacts

---

## Author

**Akhil Sachar**  
Master of Science in Statistics (Data Science)  
California State University, East Bay  
Course: STAT 653 — Statistical Natural Language Processing

---

## License

This project was developed for academic coursework at CSUEB. Please contact the author before reusing code or models for commercial purposes.
