# 📱 SMS Spam Classifier

A machine learning web application that detects whether an SMS message is **Spam** or **Ham (Normal)**. Built with Python, Scikit-learn, and Streamlit.

---

## 🚀 Live Demo

> Run locally using the steps below.

---

## 📌 Project Overview

This project uses Natural Language Processing (NLP) techniques to classify SMS messages as spam or legitimate. A Logistic Regression model is trained on the SMS Spam Collection dataset and served through an interactive Streamlit web app where users can type any message and get an instant prediction.

---

## ✨ Features

- 🔍 Real-time SMS spam detection
- 🧠 NLP pipeline with CountVectorizer + TF-IDF + Logistic Regression
- 🌐 Clean and simple Streamlit web interface
- 💾 Pre-trained model saved as `.pkl` for fast loading
- 📊 Jupyter Notebook (`nlp.py`) with full EDA and multi-model comparison (Random Forest, Naive Bayes, Logistic Regression, SVM, SGD, KNN)

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.12 |
| ML & NLP | Scikit-learn, NLTK |
| Web App | Streamlit |
| Data | Pandas, NumPy |
| Model Storage | Joblib / Pickle |

---

## 📁 Project Structure

```
sms-spam-classifier/
│
├── app.py              # Streamlit web application
├── train_model.py      # Model training script
├── nlp.py              # EDA & multi-model experimentation (Jupyter Notebook)
├── spam_model.pkl      # Trained model (generated after running train_model.py)
├── train.csv           # SMS Spam Collection dataset
└── requirements.txt    # Python dependencies
```

---

## ⚙️ How It Works

1. **Data** — The SMS Spam Collection dataset (`train.csv`) contains 5,574 messages labeled as `ham` (0) or `spam` (1).
2. **Preprocessing** — Labels are cleaned and mapped to binary integers. Missing values are dropped.
3. **Pipeline** — A Scikit-learn pipeline is built with three steps:
   - `CountVectorizer` → converts text to word count vectors
   - `TfidfTransformer` → applies TF-IDF weighting
   - `LogisticRegression` → classifies spam vs. ham
4. **Training** — The model is trained on the full dataset and saved as `spam_model.pkl`.
5. **Prediction** — The Streamlit app loads the saved model and predicts on any user-typed message.

---

## 🔬 Models Compared (in `nlp.py` Notebook)

During experimentation, the following models were evaluated using Accuracy, AUC, and F1-Score:

| Model | Notes |
|---|---|
| Logistic Regression | ✅ Selected for production |
| Naive Bayes | Strong baseline for text |
| Random Forest | Ensemble approach |
| SVM | High accuracy, slower |
| SGD Classifier | Fast linear model |
| KNN | Distance-based approach |

---

## 📦 Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-username/sms-spam-classifier.git
cd sms-spam-classifier
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

```bash
python train_model.py
```

This will generate `spam_model.pkl` in the project directory.

### 4. Run the web app

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

## 🧪 Usage

1. Open the app in your browser.
2. Type or paste any SMS message into the text box.
3. Click **"Analyze Message"**.
4. The app will display:
   - 🚨 **SPAM** — if the message is detected as spam
   - ✅ **Ham (Safe)** — if the message is normal

---

## 📊 Dataset

- **Name:** SMS Spam Collection Dataset
- **Source:** [Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
- **Size:** 5,574 SMS messages
- **Classes:** Ham (87%) / Spam (13%)

---

## 📋 Requirements

```
streamlit
pandas
scikit-learn
joblib
```

Install all with:

```bash
pip install -r requirements.txt
```

---

## 🙋‍♂️ Author

**Ganesh**  
Feel free to connect on [LinkedIn](https://www.linkedin.com/in/kethavath-ganesh-7a0981312/) or check out more projects on [GitHub](https://github.com/Ganesh628130).

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
