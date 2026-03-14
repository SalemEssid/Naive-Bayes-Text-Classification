# 📧 Spam Detection using Naive Bayes

### Comparative Study for Text Classification

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Naive%20Bayes-green)
![NLP](https://img.shields.io/badge/NLP-Text%20Classification-orange)
![Status](https://img.shields.io/badge/Project-Research%20Study-brightgreen)

---

# 📌 Project Overview

This project implements an **Email/SMS Spam Detection System** using different variants of the **Naive Bayes classifier**.

The main goal is to perform a **comparative study of Naive Bayes models for text classification**, analyzing how different **feature extraction techniques** affect performance.

This project also aims to deeply understand the **complete NLP machine learning workflow**, from raw text preprocessing to model evaluation.

The study compares:

### Naive Bayes Variants

* Multinomial Naive Bayes
* Bernoulli Naive Bayes
* Complement Naive Bayes

### Text Representation Methods

* Bag of Words (BoW)
* TF-IDF
* N-grams

---

# 🎯 Project Objectives

* Build a **complete NLP spam classification pipeline**
* Understand the **mathematical intuition of Naive Bayes**
* Compare **different Naive Bayes variants**
* Compare **different text vectorization techniques**
* Analyze model performance using **Precision, Recall, and F1-score**
* Organize the project using a **professional ML project architecture**

---

# 🧠 Machine Learning Workflow

The classification system follows the pipeline below:

```
Raw Emails / SMS
        │
        ▼
Text Preprocessing
(lowercase, punctuation removal, stopwords removal, stemming)
        │
        ▼
Tokenization
        │
        ▼
Feature Extraction
(BoW / TF-IDF / N-grams)
        │
        ▼
Naive Bayes Classifier
        │
        ▼
Prediction
        │
        ▼
Model Evaluation
(Precision / Recall / F1-score)
```

---

# 📂 Project Architecture

```
spam_nb_project/

│
├── data/
│   └── datasets/
│
├── notebooks/
│   ├── EDA.ipynb
│   └── experiments.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── vectorization.py
│   ├── models.py
│   └── evaluation.py
│
├── app/
│   └── api.py
│
├── results/
│   ├── figures/
│   ├── tables/
│   └── metrics.json
│
├── report/
│   └── paper.pdf
│
├── requirements.txt
└── README.md
```

---

# 📁 Folder Description

### `data/`

Contains the datasets used for training and testing the models.

Example dataset:

* SMS Spam Collection Dataset

---

### `notebooks/`

Interactive experimentation notebooks.

**EDA.ipynb**

* Dataset exploration
* Spam vs Ham distribution
* Word frequency analysis
* Visualizations

**experiments.ipynb**

* NLP preprocessing
* Feature engineering
* Model training
* Comparative experiments

---

### `src/`

Modular Python code used in the project.

**preprocessing.py**

Implements the NLP preprocessing pipeline:

* text cleaning
* tokenization
* stopword removal
* stemming

**vectorization.py**

Implements text representation techniques:

* Bag of Words
* TF-IDF
* N-grams

**models.py**

Contains implementations of Naive Bayes models:

* MultinomialNB
* BernoulliNB
* ComplementNB

**evaluation.py**

Model evaluation functions:

* Precision
* Recall
* F1-score
* Accuracy

---

### `app/`

Optional deployment of the spam classifier as an API.

Example:

* REST API using Flask

---

### `results/`

Stores outputs generated during experiments.

Examples:

* performance tables
* evaluation metrics
* graphs and plots
* experiment summaries

Example structure:

```
results/
   ├── figures/
   │     ├── confusion_matrix.png
   │     └── model_comparison.png
   │
   ├── tables/
   │     └── experiment_results.csv
   │
   └── metrics.json
```

---

### `report/`

Contains the final project report describing:

* problem statement
* dataset analysis
* preprocessing pipeline
* experimental results
* discussion
* conclusions

---

# 📊 Evaluation Metrics

Models are evaluated using:

### Precision

How many predicted spam emails are actually spam.

### Recall

How many real spam emails were detected.

### F1-score

Balance between precision and recall.

Spam detection is typically an **imbalanced classification problem**, making these metrics essential.

---

# 🧪 Example Results (Illustration)

| Feature Type | Precision (Spam) | Recall (Spam) | F1 Score |
| ------------ | ---------------- | ------------- | -------- |
| BoW          | 0.95             | 0.93          | 0.98     |
| TF-IDF       | 1.00             | 0.75          | 0.97     |
| N-grams      | 0.96             | 0.91          | 0.98     |

These results demonstrate how **feature representation affects spam detection performance**.

---

# 📦 Python Libraries Used

The project uses the following Python libraries:

* pandas
* numpy
* scikit-learn
* NLTK
* matplotlib
* seaborn
* Flask

---

# ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/spam_nb_project.git
cd spam_nb_project
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download required NLP resources:

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

---

# 🚀 Running Experiments

Start Jupyter Notebook:

```bash
jupyter notebook
```

Then open:

```
notebooks/experiments.ipynb
```

---

# 🔬 Future Improvements

Possible extensions of this project:

* Testing other classifiers (Logistic Regression, SVM)
* Using deep learning models (LSTM / Transformers)
* Building a web interface for spam detection
* Deploying the model as an online API
* Building an automated experiment pipeline

---

# 👨‍💻 Author

Engineering student focusing on **Machine Learning, Data Science, and NLP research**.

Goal: Become a **Machine Learning Research Engineer**.

---

# 📜 License

This project is created for **educational and research purposes**.
