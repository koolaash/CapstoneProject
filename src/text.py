"""Part C: Ticket Text Classification pipeline and model training.

Implements text cleaning, preprocessing (stop-word removal + stemming),
manual TF-IDF calculation, BoW/TF-IDF feature extraction, Classifier 1
(TF-IDF + LogisticRegression), Classifier 2 (all-MiniLM-L6-v2 + PyTorch MLP),
and the unified `classify_ticket(text)` inference function.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "raw" / "tickets.csv"
MODELS_DIR = ROOT_DIR / "models"
TFIDF_MODEL_PATH = MODELS_DIR / "ticket_tfidf_v1.pkl"
MLP_MODEL_PATH = MODELS_DIR / "ticket_mlp_v1.pt"
MODEL_META_PATH = MODELS_DIR / "ticket_classifier_meta.json"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
RANDOM_STATE = 42

# Lazy-loaded inference caches
_CACHED_TFIDF_PIPELINE: Pipeline | None = None
_CACHED_MLP_BUNDLE: dict | None = None
_CACHED_EMBEDDER: SentenceTransformer | None = None
_CACHED_BEST_MODEL: str | None = None


def _stem_word(word: str) -> str:
    """Apply a lightweight, deterministic English suffix stemmer."""
    if len(word) <= 3:
        return word

    # Step 1: common plurals and past/progressive endings
    if word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("ies") and len(word) > 4:
        word = word[:-2]
    elif word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        word = word[:-1]

    if word.endswith("eed") and len(word) > 4:
        word = word[:-1]
    elif word.endswith("ed") and len(word) > 4:
        stem = word[:-2]
        if any(c in "aeiou" for c in stem):
            word = stem
            if word.endswith(("at", "bl", "iz")):
                word += "e"
            elif len(word) >= 2 and word[-1] == word[-2] and word[-1] not in "lsz":
                word = word[:-1]
    elif word.endswith("ing") and len(word) > 5:
        stem = word[:-3]
        if any(c in "aeiou" for c in stem):
            word = stem
            if word.endswith(("at", "bl", "iz")):
                word += "e"
            elif len(word) >= 2 and word[-1] == word[-2] and word[-1] not in "lsz":
                word = word[:-1]

    # Step 2: common derivational suffixes
    for suffix, repl in (
        ("ational", "ate"),
        ("tional", "tion"),
        ("ization", "ize"),
        ("ation", "ate"),
        ("fulness", "ful"),
        ("ousness", "ous"),
        ("iveness", "ive"),
        ("ement", ""),
        ("ment", ""),
        ("ness", ""),
        ("able", ""),
        ("ible", ""),
        ("ally", "al"),
        ("ly", ""),
    ):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)] + repl
            break

    return word


def clean_text(s: str) -> str:
    """Clean ticket text in exact order:
    1. lowercase
    2. regex remove URLs, @mentions, order references (e.g. order #ORD000123), and #hashtags
    3. remove punctuation and digits
    4. tokenise into words and return space-joined cleaned string
    """
    text = str(s).lower()
    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Remove order references such as 'order #ord000123' before hashtag removal
    text = re.sub(r"\border\s*#?\s*ord\d+\b", " ", text)
    text = re.sub(r"\border\s+#[a-z0-9]+\b", " ", text)
    # Remove @mentions and #hashtags
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    # Remove any standalone order IDs like ord000123
    text = re.sub(r"\bord\d+\b", " ", text)
    # Remove punctuation and digits
    text = re.sub(r"[^a-z\s]", " ", text)
    # Tokenise into words and normalize whitespace
    tokens = text.split()
    return " ".join(tokens)


def preprocess(s: str) -> str:
    """Clean text, remove English stop words, and apply stemming."""
    cleaned = clean_text(s)
    tokens = [
        _stem_word(tok)
        for tok in cleaned.split()
        if tok not in ENGLISH_STOP_WORDS
    ]
    return " ".join(tokens)


def tfidf_manual(
    corpus: Sequence[str] | Sequence[Sequence[str]],
    doc_index: int,
    term: str,
) -> float:
    """Compute TF-IDF manually for `term` in `corpus[doc_index]`.

    TF = (count of term in doc) / (total terms in doc)
    IDF = log(total docs / docs containing term)
    Returns TF * IDF.
    """
    if doc_index < 0 or doc_index >= len(corpus):
        raise IndexError(f"doc_index {doc_index} out of range for corpus of size {len(corpus)}")

    tokenized_docs = [
        doc.split() if isinstance(doc, str) else list(doc)
        for doc in corpus
    ]
    doc_tokens = tokenized_docs[doc_index]
    total_terms = len(doc_tokens)
    if total_terms == 0:
        return 0.0

    term_count = doc_tokens.count(term)
    if term_count == 0:
        return 0.0

    tf = term_count / total_terms
    total_docs = len(tokenized_docs)
    docs_with_term = sum(1 for tokens in tokenized_docs if term in tokens)
    if docs_with_term == 0:
        return 0.0

    idf = math.log(total_docs / docs_with_term)
    return tf * idf


class TicketMLP(nn.Module):
    """PyTorch MLP classifier over 384-dim sentence embeddings."""

    def __init__(self, input_dim: int = 384, num_classes: int = 6, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _get_embedder() -> SentenceTransformer:
    global _CACHED_EMBEDDER
    if _CACHED_EMBEDDER is None:
        from src.rag import get_embedding_model

        _CACHED_EMBEDDER = get_embedding_model()
    return _CACHED_EMBEDDER


def _verify_clean_text(df: pd.DataFrame) -> None:
    """Assert that clean_text leaves no URLs, mentions, hashtags, order refs, punctuation, or digits."""
    for raw in df["ticket_text"]:
        cleaned = clean_text(raw)
        assert "http" not in cleaned and "www." not in cleaned, f"URL remained: {cleaned}"
        assert "@" not in cleaned, f"Mention remained: {cleaned}"
        assert "#" not in cleaned, f"Hashtag remained: {cleaned}"
        assert not re.search(r"\bord\d+\b", cleaned), f"Order ref remained: {cleaned}"
        assert not re.search(r"[^a-z\s]", cleaned), f"Punctuation/digit remained: {cleaned}"


def _format_confusion_dict(cm: np.ndarray, labels: list[str]) -> dict[str, dict[str, int]]:
    return {
        true_lbl: {pred_lbl: int(cm[i, j]) for j, pred_lbl in enumerate(labels)}
        for i, true_lbl in enumerate(labels)
    }


def train_and_evaluate(save_models: bool = True) -> dict:
    """Run the full Part C pipeline: cleaning, BoW/TF-IDF, Classifier 1 & Classifier 2."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    df = pd.read_csv(DATA_PATH)
    _verify_clean_text(df)

    df["cleaned_text"] = df["ticket_text"].apply(clean_text)
    df["preprocessed_text"] = df["ticket_text"].apply(preprocess)

    # BoW & TF-IDF over all 900 preprocessed tickets for corpus statistics
    bow_vec = CountVectorizer()
    bow_mat = bow_vec.fit_transform(df["preprocessed_text"])
    tfidf_corpus_vec = TfidfVectorizer()
    tfidf_corpus_mat = tfidf_corpus_vec.fit_transform(df["preprocessed_text"])

    bow_total_cells = bow_mat.shape[0] * bow_mat.shape[1]
    bow_zero_pct = 100.0 * (1.0 - bow_mat.nnz / bow_total_cells)
    tfidf_total_cells = tfidf_corpus_mat.shape[0] * tfidf_corpus_mat.shape[1]
    tfidf_zero_pct = 100.0 * (1.0 - tfidf_corpus_mat.nnz / tfidf_total_cells)

    # 80/20 stratified split
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx,
        test_size=0.2,
        stratify=df["category"],
        random_state=RANDOM_STATE,
    )

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_df["category"])
    y_test = label_encoder.transform(test_df["category"])
    class_names = list(label_encoder.classes_)

    # ------------------------------------------------------------------
    # Classifier 1: TF-IDF + LogisticRegression (fitted on train only)
    # ------------------------------------------------------------------
    tfidf_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    tfidf_pipeline.fit(train_df["preprocessed_text"], y_train)
    y_pred_c1 = tfidf_pipeline.predict(test_df["preprocessed_text"])
    y_prob_c1 = tfidf_pipeline.predict_proba(test_df["preprocessed_text"])

    c1_macro_f1 = float(f1_score(y_test, y_pred_c1, average="macro"))
    assert c1_macro_f1 >= 0.85, f"Classifier 1 macro-F1 {c1_macro_f1:.4f} < 0.85"

    c1_report = classification_report(
        y_test, y_pred_c1, target_names=class_names, output_dict=True, zero_division=0
    )
    c1_cm = confusion_matrix(y_test, y_pred_c1)

    if save_models:
        joblib.dump(
            {"pipeline": tfidf_pipeline, "classes": class_names},
            TFIDF_MODEL_PATH,
        )

    # ------------------------------------------------------------------
    # Classifier 2: all-MiniLM-L6-v2 + PyTorch MLP
    # ------------------------------------------------------------------
    embedder = _get_embedder()
    X_train_emb = embedder.encode(
        train_df["cleaned_text"].tolist(),
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    X_test_emb = embedder.encode(
        test_df["cleaned_text"].tolist(),
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    assert X_train_emb.shape[1] == 384, f"Expected 384 cols, got {X_train_emb.shape[1]}"
    assert X_test_emb.shape[1] == 384, f"Expected 384 cols, got {X_test_emb.shape[1]}"

    X_train_t = torch.tensor(X_train_emb, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test_emb, dtype=torch.float32)

    mlp = TicketMLP(input_dim=384, num_classes=len(class_names), dropout=0.3)
    criterion = nn.CrossEntropyLoss()
    lr = 1e-3
    weight_decay = 1e-4
    optimizer = torch.optim.Adam(mlp.parameters(), lr=lr, weight_decay=weight_decay)

    epochs = 120
    loss_history: list[tuple[int, float]] = []
    mlp.train()
    for epoch in range(1, epochs + 1):
        # Explicit 5-step training loop
        optimizer.zero_grad()
        logits = mlp(X_train_t)
        loss = criterion(logits, y_train_t)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            loss_history.append((epoch, float(loss.item())))

    mlp.eval()
    with torch.no_grad():
        test_logits = mlp(X_test_t)
        test_probs_c2 = torch.softmax(test_logits, dim=1).numpy()
        y_pred_c2 = np.argmax(test_probs_c2, axis=1)

    c2_macro_f1 = float(f1_score(y_test, y_pred_c2, average="macro"))
    c2_report = classification_report(
        y_test, y_pred_c2, target_names=class_names, output_dict=True, zero_division=0
    )
    c2_cm = confusion_matrix(y_test, y_pred_c2)

    if save_models:
        torch.save(
            {
                "model_state_dict": mlp.state_dict(),
                "classes": class_names,
                "input_dim": 384,
                "num_classes": len(class_names),
                "dropout": 0.3,
                "embedding_model": EMBEDDING_MODEL_NAME,
            },
            MLP_MODEL_PATH,
        )

    chosen_model = "mlp" if c2_macro_f1 >= c1_macro_f1 else "tfidf"
    if save_models:
        with open(MODEL_META_PATH, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "chosen_model": chosen_model,
                    "c1_macro_f1": c1_macro_f1,
                    "c2_macro_f1": c2_macro_f1,
                    "classes": class_names,
                },
                f,
                indent=2,
            )

    # Collect misclassified test tickets from both classifiers
    misclassified = []
    for i in range(len(test_df)):
        true_lbl = class_names[int(y_test[i])]
        pred_c1_lbl = class_names[int(y_pred_c1[i])]
        pred_c2_lbl = class_names[int(y_pred_c2[i])]
        if pred_c1_lbl != true_lbl:
            misclassified.append({
                "ticket_id": test_df.loc[i, "ticket_id"],
                "text": test_df.loc[i, "ticket_text"],
                "true": true_lbl,
                "predicted": pred_c1_lbl,
                "confidence": float(np.max(y_prob_c1[i])),
                "classifier": "Classifier 1 (TF-IDF + LogReg)",
            })
        if pred_c2_lbl != true_lbl:
            misclassified.append({
                "ticket_id": test_df.loc[i, "ticket_id"],
                "text": test_df.loc[i, "ticket_text"],
                "true": true_lbl,
                "predicted": pred_c2_lbl,
                "confidence": float(np.max(test_probs_c2[i])),
                "classifier": "Classifier 2 (MiniLM + PyTorch MLP)",
            })

    return {
        "n_rows": len(df),
        "category_counts": df["category"].value_counts().to_dict(),
        "train_size": len(train_df),
        "test_size": len(test_df),
        "classes": class_names,
        "bow": {
            "vocab_size": len(bow_vec.vocabulary_),
            "shape": list(bow_mat.shape),
            "zero_pct": bow_zero_pct,
        },
        "tfidf": {
            "vocab_size": len(tfidf_corpus_vec.vocabulary_),
            "shape": list(tfidf_corpus_mat.shape),
            "zero_pct": tfidf_zero_pct,
        },
        "classifier_1": {
            "macro_f1": c1_macro_f1,
            "accuracy": float(c1_report["accuracy"]),
            "report": c1_report,
            "confusion_matrix": _format_confusion_dict(c1_cm, class_names),
        },
        "classifier_2": {
            "macro_f1": c2_macro_f1,
            "accuracy": float(c2_report["accuracy"]),
            "report": c2_report,
            "confusion_matrix": _format_confusion_dict(c2_cm, class_names),
            "loss_history": loss_history,
            "lr": lr,
            "weight_decay": weight_decay,
            "epochs": epochs,
        },
        "chosen_model": chosen_model,
        "misclassified": misclassified,
    }


def _load_chosen_model() -> str:
    global _CACHED_BEST_MODEL
    if _CACHED_BEST_MODEL is None:
        if MODEL_META_PATH.exists():
            with open(MODEL_META_PATH, "r", encoding="utf-8") as f:
                _CACHED_BEST_MODEL = json.load(f).get("chosen_model", "mlp")
        elif MLP_MODEL_PATH.exists():
            _CACHED_BEST_MODEL = "mlp"
        else:
            _CACHED_BEST_MODEL = "tfidf"
    return _CACHED_BEST_MODEL


def classify_ticket(text: str) -> tuple[str, float]:
    """Classify a raw support ticket string and return (category, confidence)."""
    global _CACHED_TFIDF_PIPELINE, _CACHED_MLP_BUNDLE
    chosen = _load_chosen_model()

    if chosen == "tfidf":
        if _CACHED_TFIDF_PIPELINE is None:
            bundle = joblib.load(TFIDF_MODEL_PATH)
            _CACHED_TFIDF_PIPELINE = bundle
        pipeline = _CACHED_TFIDF_PIPELINE["pipeline"]
        classes = _CACHED_TFIDF_PIPELINE["classes"]
        processed = preprocess(text)
        probs = pipeline.predict_proba([processed])[0]
        idx = int(np.argmax(probs))
        return str(classes[idx]), float(probs[idx])

    if _CACHED_MLP_BUNDLE is None:
        ckpt = torch.load(MLP_MODEL_PATH, map_location="cpu", weights_only=True)
        model = TicketMLP(
            input_dim=ckpt["input_dim"],
            num_classes=ckpt["num_classes"],
            dropout=ckpt.get("dropout", 0.3),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        _CACHED_MLP_BUNDLE = {"model": model, "classes": ckpt["classes"]}

    embedder = _get_embedder()
    cleaned = clean_text(text)
    emb = embedder.encode([cleaned], convert_to_numpy=True, show_progress_bar=False)
    with torch.no_grad():
        logits = _CACHED_MLP_BUNDLE["model"](torch.tensor(emb, dtype=torch.float32))
        probs = torch.softmax(logits, dim=1)[0].numpy()
    idx = int(np.argmax(probs))
    return str(_CACHED_MLP_BUNDLE["classes"][idx]), float(probs[idx])


if __name__ == "__main__":
    results = train_and_evaluate(save_models=True)
    print(json.dumps({
        "n_rows": results["n_rows"],
        "bow": results["bow"],
        "tfidf": results["tfidf"],
        "c1_macro_f1": results["classifier_1"]["macro_f1"],
        "c2_macro_f1": results["classifier_2"]["macro_f1"],
        "chosen_model": results["chosen_model"],
    }, indent=2))
    cat, conf = classify_ticket("my order has not arrived and it is late")
    print(f"Sample classify_ticket -> ({cat!r}, {conf:.4f})")
