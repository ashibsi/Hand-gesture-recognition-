import argparse
import os
import sys
import traceback
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import datetime

def log(msg):
    t = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{t}] {msg}")
    sys.stdout.flush()

def load_csv(path):
    log(f"Attempting to load CSV: {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV file not found: {path}")
    df = pd.read_csv(path)
    log(f"CSV loaded: {len(df)} rows, {len(df.columns)} columns")
    if 'label' not in df.columns:
        raise ValueError("CSV does not contain 'label' column.")
    return df

def prepare_xy(df):
    X = df.drop(columns=["label"]).values
    y = df["label"].values
    return X.astype(float), y

def train(X, y_enc):
    log("Splitting data (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )
    log(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    log("Scaling features...")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    try:
        log("Training SVM (rbf kernel)...")
        clf = SVC(kernel="rbf", probability=True)
        clf.fit(X_train_s, y_train)
        preds = clf.predict(X_test_s)
        acc = accuracy_score(y_test, preds)
        log(f"SVM accuracy: {acc:.4f}")
        log("Classification report:\n" + classification_report(y_test, preds))
    except Exception as e:
        log(f"SVM failed ({e}), using RandomForest...")
        clf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)
        log(f"RandomForest accuracy: {acc:.4f}")
        log("Classification report:\n" + classification_report(y_test, preds))

    return clf, scaler

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", "-c", default="gesture_data.csv")
    parser.add_argument("--model", "-m", default="gesture_model.joblib")
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()

    log(f"Arguments: {args}")

    try:
        df = load_csv(args.csv)
    except Exception as e:
        log("Error loading CSV: " + str(e))
        traceback.print_exc()
        return

    try:
        X, y = prepare_xy(df)
        unique, counts = np.unique(y, return_counts=True)
        log("Label distribution: " + ", ".join([f"{u}:{c}" for u, c in zip(unique, counts)]))
    except Exception as e:
        log("Error preparing data: " + str(e))
        traceback.print_exc()
        return

    if len(np.unique(y)) < 2:
        log("Need at least two different labels to train a classifier.")
        return

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    log("Labels encoded: " + ", ".join(le.classes_))

    try:
        clf, scaler = train(X, y_enc)
    except Exception as e:
        log("Training failed: " + str(e))
        traceback.print_exc()
        return

    try:
        joblib.dump({"model": clf, "scaler": scaler, "le": le}, args.model)
        log(f"Model saved to {args.model}")
    except Exception as e:
        log("Error saving model: " + str(e))
        traceback.print_exc()

    log("Training complete.")

if __name__ == "__main__":
    main()
