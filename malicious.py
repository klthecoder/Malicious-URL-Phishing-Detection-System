import re
import os
import joblib
import tldextract
import numpy as np
import pandas as pd

from urllib.parse import urlparse
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix
from xgboost import XGBClassifier

# ------------------ LOAD DATA ------------------
df = pd.read_csv("url.csv")

# Fix column names if needed
if 'url' not in df.columns:
    for alt in ['URL', 'link', 'site', 'web']:
        if alt in df.columns:
            df.rename(columns={alt: 'url'}, inplace=True)
            break

if 'label' not in df.columns:
    for alt in ['class', 'is_phishing', 'target', 'label_name']:
        if alt in df.columns:
            df.rename(columns={alt: 'label'}, inplace=True)
            break

# Convert labels to binary
if df['label'].dtype == object:
    df['label'] = df['label'].astype(str).str.lower().map(
        lambda s: 1 if ('phish' in s or 'mal' in s or s in ['1', 'true', 'yes']) else 0
    )

df = df.dropna(subset=['url', 'label']).reset_index(drop=True)

# ------------------ FEATURE ENGINEERING ------------------

def safe_parse(url):
    try:
        return urlparse(url)
    except:
        return urlparse("")

def has_ip(url):
    return int(bool(re.match(r'^(?:\d{1,3}\.){3}\d{1,3}$', safe_parse(url).netloc)))

def count_digits(s):
    return sum(ch.isdigit() for ch in s)

def count_special(s):
    return sum((not ch.isalnum()) and ch not in ['.', '/', ':', '?', '&', '=', '-', '_', '~'] for ch in s)

def extract_tld(url):
    return tldextract.extract(url).suffix or ''

def num_subdomains(url):
    ext = tldextract.extract(url)
    return 0 if ext.subdomain == '' else ext.subdomain.count('.') + 1

def lexical_features(url):
    u = str(url).strip()
    p = safe_parse(u)

    return {
        'url_len': len(u),
        'num_dots': u.count('.'),
        'num_hyphens': u.count('-'),
        'num_underscores': u.count('_'),
        'num_slashes': u.count('/'),
        'num_qmarks': u.count('?'),
        'num_eq': u.count('='),
        'num_at': u.count('@'),
        'num_percent': u.count('%'),
        'num_digits': count_digits(u),
        'digit_ratio': count_digits(u) / (len(u) + 1),
        'has_ip': has_ip(u),
        'subdomain_count': num_subdomains(u),
        'path_len': len(p.path),
        'query_len': len(p.query),
        'count_special': count_special(u)
    }

# Apply features
df_features = pd.concat(
    [df, df['url'].apply(lexical_features).apply(pd.Series)],
    axis=1
)

# ------------------ TEXT FEATURES ------------------

def url_tokenizer(url):
    return [t for t in re.split(r'[\W_]+', str(url)) if t]

tfidf = TfidfVectorizer(
    tokenizer=url_tokenizer,
    analyzer='word',
    ngram_range=(1, 2),
    max_features=2000
)

X_text = tfidf.fit_transform(df_features['url'])

# ------------------ NUMERICAL FEATURES ------------------

num_cols = [
    'url_len','num_dots','num_hyphens','num_underscores','num_slashes',
    'num_qmarks','num_eq','num_at','num_percent','num_digits',
    'digit_ratio','has_ip','subdomain_count','path_len','query_len','count_special'
]

scaler = StandardScaler()
X_num = scaler.fit_transform(df_features[num_cols].fillna(0))

# Combine features
X = hstack([X_text, csr_matrix(X_num)]).tocsr()
y = df_features['label'].astype(int).values

# ------------------ TRAIN TEST SPLIT ------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------ MODEL TRAINING ------------------

rf = RandomForestClassifier(
    n_estimators=200,
    n_jobs=-1,
    random_state=42,
    class_weight='balanced'
)

rf.fit(X_train, y_train)

# Evaluation
y_pred = rf.predict(X_test)

print("\n--- RANDOM FOREST RESULTS ---")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1]))

print("Train Accuracy:", rf.score(X_train, y_train))
print("Test Accuracy:", rf.score(X_test, y_test))

# ------------------ XGBOOST ------------------

xgb = XGBClassifier(
    use_label_encoder=False,
    eval_metric='logloss',
    n_estimators=200,
    n_jobs=-1,
    random_state=42
)

xgb.fit(X_train, y_train)

print("\n--- XGBOOST RESULTS ---")
print(classification_report(y_test, xgb.predict(X_test)))

# ------------------ SAVE MODELS ------------------

os.makedirs("models", exist_ok=True)

joblib.dump(rf, "models/rf_model.joblib")
joblib.dump(tfidf, "models/tfidf.joblib")
joblib.dump(scaler, "models/scaler.joblib")

# ------------------ LOAD & PREDICT ------------------

_loaded = {}

def load_artifacts():
    global _loaded
    if not _loaded:
        _loaded['model'] = joblib.load("models/rf_model.joblib")
        _loaded['tfidf'] = joblib.load("models/tfidf.joblib")
        _loaded['scaler'] = joblib.load("models/scaler.joblib")
    return _loaded

def predict_url(url, threshold=0.5):
    L = load_artifacts()

    tf = L['tfidf'].transform([url])

    lex = pd.Series(lexical_features(url)).to_frame().T[num_cols].fillna(0)
    lex_scaled = L['scaler'].transform(lex)

    X_local = hstack([tf, csr_matrix(lex_scaled)]).tocsr()

    prob = L['model'].predict_proba(X_local)[0, 1]

    return {
        'url': url,
        'phishing_probability': float(prob),
        'prediction': "Phishing" if prob >= threshold else "Safe"
    }

# ------------------ TEST ------------------

test_urls = [
    "http://www.bank-secure-login.com/login",
    "https://accounts.google.com.signin.example.com",
    "https://www.google.com/"
]

for url in test_urls:
    print(predict_url(url))