# 🛡️ Malicious URL & Phishing Detection System

## 📌 Overview

This project is a **Machine Learning-based Malicious URL Detection System** that identifies whether a URL is **safe or phishing/malicious**.

It combines:

* 🔍 **Lexical feature engineering** (URL structure analysis)
* 🧠 **Natural Language Processing (TF-IDF)**
* 🤖 **Machine Learning models (Random Forest & XGBoost)**

The system can be used for **real-time phishing detection** and cybersecurity applications.

---

## 🚀 Features

* 🔎 Detects phishing and malicious URLs
* 🧬 Extracts advanced URL-based features
* 🧠 Uses TF-IDF for text-based pattern detection
* 🌲 Random Forest + ⚡ XGBoost models
* 📊 Model evaluation (Accuracy, Precision, Recall, ROC-AUC)
* 💾 Model saving & loading using Joblib
* 🔮 Real-time URL prediction function

---

## 🛠️ Tech Stack

* **Python**
* **Scikit-learn**
* **XGBoost**
* **Pandas, NumPy**
* **TF-IDF Vectorizer**
* **tldextract**
* **Joblib**

---

## 📂 Project Structure

```id="vwd1nm"
malicious-malware/
│
├── malicious.py              # Main training & prediction script
├── detection.ipynb           # Notebook (experiments & analysis)
├── phishing_site_urls.csv    # Dataset
├── models/                   # Saved models (auto-created)
│   ├── rf_model.joblib
│   ├── tfidf.joblib
│   └── scaler.joblib
└── README.md
```

---

## ⚙️ Installation

### 1️⃣ Clone the repository

```id="lpf3zs"
git clone https://github.com/your-username/malicious-url-detection.git
cd malicious-url-detection
```

### 2️⃣ Install dependencies

```id="1g9fqm"
pip install pandas numpy scikit-learn xgboost tldextract joblib scipy
```

---

## ▶️ Usage

### 🔹 Run the model

```id="f9l2x3"
python malicious.py
```

---

### 🔹 Predict a URL

```python id="j8sz3h"
from malicious import predict_url

result = predict_url("http://example-login-secure.com")
print(result)
```

### 🔹 Example Output

```json id="2z8cs6"
{
  "url": "http://example-login-secure.com",
  "phishing_probability": 0.91,
  "prediction": "Phishing"
}
```

---

## 🧠 How It Works

### 1. Feature Engineering

Extracts:

* URL length
* Special characters
* Number of digits
* Subdomains
* IP presence
* Query & path length

---

### 2. Text Processing

* Tokenizes URLs
* Applies **TF-IDF vectorization**
* Captures suspicious keywords like:

  * login
  * secure
  * verify

---

### 3. Model Training

* Random Forest Classifier
* XGBoost Classifier

---

### 4. Prediction Pipeline

* Loads saved models
* Transforms input URL
* Outputs probability + classification

---

## 📊 Evaluation Metrics

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC

---

## 🔒 Security Use Cases

* Phishing website detection
* Email security filtering
* Browser extensions
* Fraud prevention systems

---

## ⚠️ Limitations

* Depends on dataset quality
* May not detect zero-day attacks
* Requires periodic retraining

---

## 🔮 Future Improvements

* 🌐 Deploy using Flask/Streamlit
* 📱 Build browser extension
* 🔄 Real-time API integration
* 🧠 Deep Learning models (LSTM, BERT)

---

## 🤝 Contributing

Contributions are welcome!
Feel free to fork the repo and submit a pull request.

---

## 📜 License

This project is licensed under the MIT License.

---

## 👩‍💻 Author

Vedika Lundia

---

## ⭐ Acknowledgements

* Open-source cybersecurity datasets
* Machine Learning community
