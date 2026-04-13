# =========================================================
# 1. IMPORT LIBRARIES
# =========================================================
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import re
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_curve, auc
)
from sklearn.pipeline import Pipeline
import joblib

# NLP nâng cao
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords")
nltk.download("wordnet")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# =========================================================
# 2. LOAD DATA
# =========================================================
df = pd.read_csv("sentiment_data.csv")

df["label"] = df["sentiment"].map({1: "Positive", 0: "Negative"})
print("Dataset shape:", df.shape)
print(df["label"].value_counts())

# =========================================================
# 3. PREPROCESSING
# =========================================================
def preprocess(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", "", text)

    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]

    return " ".join(words)

df["clean"] = df["review"].apply(preprocess)
df["word_count"] = df["clean"].apply(lambda x: len(x.split()))
df["char_count"] = df["clean"].apply(len)

# =========================================================
# 4. TRAIN TEST SPLIT
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["sentiment"],
    test_size=0.2, random_state=42, stratify=df["sentiment"]
)

print("Train:", len(X_train), "| Test:", len(X_test))

# =========================================================
# 5. MODELS
# =========================================================
models = {
    "Logistic Regression": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1,2))),
        ("clf", LogisticRegression(max_iter=1000))
    ]),
    
    "Naive Bayes": Pipeline([
        ("cv", CountVectorizer(max_features=5000)),
        ("clf", MultinomialNB())
    ]),
    
    "Linear SVC": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1,2))),
        ("clf", LinearSVC())
    ]),
    
    "SGD Classifier": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000)),
        ("clf", SGDClassifier())
    ])
}

# =========================================================
# 6. TRAIN & EVALUATE
# =========================================================
results = {}

for name, model in models.items():
    print("\n" + "="*50)
    print("Training:", name)
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    results[name] = {"model": model, "accuracy": acc, "y_pred": y_pred}
    
    print("Accuracy:", acc)
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d")
    plt.title(name)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"{name}_cm.png")

# =========================================================
# 7. CROSS VALIDATION
# =========================================================
print("\n=== CROSS VALIDATION ===")
for name, model in models.items():
    scores = cross_val_score(model, df["clean"], df["sentiment"], cv=5)
    print(f"{name:20s}: {scores.mean():.4f} ± {scores.std():.4f}")

# =========================================================
# 8. BEST MODEL
# =========================================================
best_name = max(results, key=lambda x: results[x]["accuracy"])
best_model = results[best_name]["model"]

print("\nBest Model:", best_name)

# =========================================================
# 9. ROC CURVE
# =========================================================
if hasattr(best_model, "predict_proba"):
    y_prob = best_model.predict_proba(X_test)[:,1]

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    plt.plot([0,1],[0,1], linestyle="--")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve")
    plt.legend()
    plt.savefig("roc_curve.png")

# =========================================================
# 10. RESULT TABLE
# =========================================================
result_df = pd.DataFrame({
    "Model": list(results.keys()),
    "Accuracy": [results[m]["accuracy"] for m in results]
}).sort_values(by="Accuracy", ascending=False)

print("\nModel Comparison:")
print(result_df)

# =========================================================
# 11. SAVE MODEL
# =========================================================
joblib.dump(best_model, "best_sentiment_model.pkl")
print("Model saved!")

# =========================================================
# 12. TEST NEW SAMPLES
# =========================================================
samples = [
    "This movie was absolutely fantastic!",
    "Worst film ever. So boring.",
    "It was okay, not great but not bad either."
]

print("\nPredictions:")
for s in samples:
    clean_s = preprocess(s)
    pred = best_model.predict([clean_s])[0]
    label = "Positive" if pred == 1 else "Negative"
    print(f"[{label}] {s}")