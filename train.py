from pathlib import Path
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer\nfrom sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)

from src.preprocessing import clean_text

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "aclImdb"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

# Reduce MAX_FEATURES or CV_FOLDS if training is too slow on your computer.
MAX_FEATURES = 30000
CV_FOLDS = 3
RANDOM_STATE = 42

def load_reviews(split: str):
    texts, labels = [], []
    for label_name, label_value in (("neg", 0), ("pos", 1)):
        folder = DATA / split / label_name
        if not folder.exists():
            raise FileNotFoundError(
                f"Missing folder: {folder}\nRun: python download_dataset.py"
            )
        for file in sorted(folder.glob("*.txt")):
            try:
                texts.append(clean_text(file.read_text(encoding="utf-8", errors="ignore")))
                labels.append(label_value)
            except OSError as exc:
                print(f"Skipping {file.name}: {exc}")
    return texts, labels

def build_search(vectorizer, classifier):
    pipeline = Pipeline([
        ("vectorizer", vectorizer),
        ("classifier", classifier),
    ])
    # Same basic search protocol is applied to each candidate model.
    params = {
        "vectorizer__ngram_range": [(1, 1), (1, 2)],
        "vectorizer__max_features": [MAX_FEATURES],
        "vectorizer__min_df": [2],
    }
    if isinstance(classifier, MultinomialNB):
        params["classifier__alpha"] = [0.5, 1.0]
    elif isinstance(classifier, LogisticRegression):
        params["classifier__C"] = [1.0, 2.0]
    else:
        params["classifier__C"] = [0.5, 1.0]
    return GridSearchCV(
        pipeline, params, cv=CV_FOLDS, scoring="f1",
        n_jobs=-1, verbose=1, refit=True
    )

def score_model(name, model, X, y):
    pred = model.predict(X)
    return {
        "model": name,
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1_score": f1_score(y, pred, zero_division=0),
    }

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    print("Loading IMDb training reviews...")
    X_all, y_all = load_reviews("train")
    print(f"Training-folder records loaded: {len(X_all)}")
    print(f"Positive: {sum(y_all)}, Negative: {len(y_all)-sum(y_all)}")

    X_train, X_valid, y_train, y_valid = train_test_split(
        X_all, y_all, test_size=0.20, random_state=RANDOM_STATE, stratify=y_all
    )

    classifiers = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1500, solver="liblinear"),
        "Linear SVM": LinearSVC(),
    }
    vectorizers = {
        "Bag-of-Words": CountVectorizer(
            preprocessor=None, tokenizer=None, stop_words=stop_words,
            token_pattern=r"(?u)\b\w\w+\b"
        ),
        "TF-IDF": TfidfVectorizer(
            stop_words=stop_words, token_pattern=r"(?u)\b\w\w+\b",
            sublinear_tf=True
        ),
    }

    results, fitted = [], {}
    for feature_name, vectorizer in vectorizers.items():
        for model_name, classifier in classifiers.items():
            key = f"{model_name} + {feature_name}"
            print(f"\n===== Training: {key} =====")
            search = build_search(vectorizer, classifier)
            search.fit(X_train, y_train)
            fitted[key] = search.best_estimator_
            row = score_model(key, search.best_estimator_, X_valid, y_valid)
            row["best_cv_f1"] = search.best_score_
            row["best_parameters"] = str(search.best_params_)
            results.append(row)
            print(f"Validation F1: {row['f1_score']:.4f}")

    results_df = pd.DataFrame(results).sort_values("f1_score", ascending=False)
    results_df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    best_name = results_df.iloc[0]["model"]
    best_model = fitted[best_name]
    print(f"\nSelected using validation F1: {best_name}")

    # Final independent evaluation on the official IMDb test partition.
    print("\nLoading official IMDb test reviews...")
    X_test, y_test = load_reviews("test")
    test_metrics = score_model(best_name, best_model, X_test, y_test)
    y_pred = best_model.predict(X_test)
    test_metrics["selected_model"] = best_name
    test_metrics["test_records"] = len(X_test)

    with open(REPORT_DIR / "test_results.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=4)

    with open(REPORT_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Selected model: {best_name}\n\n")
        f.write(classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Negative", "Positive"],
                yticklabels=["Negative", "Positive"])
    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
    metadata = {
        "model_name": best_name,
        "test_metrics": test_metrics,
        "best_parameters": fitted[best_name].get_params(),
    }
    # Save only simple metadata for app display; no need to serialise estimator params.
    with open(MODEL_DIR / "model_info.json", "w", encoding="utf-8") as f:
        json.dump({"model_name": best_name, "test_metrics": test_metrics}, f, indent=4)

    print("\n===== FINAL OFFICIAL TEST RESULTS =====")
    for metric in ("accuracy", "precision", "recall", "f1_score"):
        print(f"{metric}: {test_metrics[metric]:.4f}")
    print(f"Saved model: {MODEL_DIR / 'best_model.joblib'}")
    print(f"Saved reports: {REPORT_DIR}")

if __name__ == "__main__":
    main()
