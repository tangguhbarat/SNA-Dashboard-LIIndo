"""
Weekly Sunday 03:30 WIB IndoBERT Fine-Tuning for LII (`max_length=256` + Class Weights)
=======================================================================================
Combines `data/gold_standard_annotated_1000.csv` with newly accumulated hard
samples from `data/gold_standard_active_learning.csv`, trains Sentiment (3-class)
and Plutchik Emotion (9-class) models with class-balanced loss on CPU/GPU, and
atomically promotes new weights only if validation Macro-F1 passes quality gate.
"""

import os
import json
import shutil
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd

WIB = timezone(timedelta(hours=7))
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT_DIR, "data")
MODELS_DIR = os.path.join(ROOT_DIR, "models")

GOLD_BASE_CSV = os.path.join(DATA_DIR, "gold_standard_annotated_1000.csv")
GOLD_AL_CSV = os.path.join(DATA_DIR, "gold_standard_active_learning.csv")

SENT_MAP = {"Negatif": 0, "Netral": 1, "Positif": 2}
EMO_MAP = {
    "Trust": 0, "Anticipation": 1, "Joy": 2, "Disgust": 3,
    "Fear": 4, "Sadness": 5, "Anger": 6, "Surprise": 7, "Neutral": 8,
}


def load_merged_gold_standard() -> pd.DataFrame:
    frames = []
    if os.path.exists(GOLD_BASE_CSV):
        df_b = pd.read_csv(GOLD_BASE_CSV)
        txt_col = next((c for c in ["cleaned_content", "raw_content", "content", "text"] if c in df_b.columns), None)
        sent_col = next((c for c in ["gemini_sentiment", "gold_sentiment", "sentiment_name", "sentiment"] if c in df_b.columns), None)
        emo_col = next((c for c in ["gemini_emotion", "gold_emotion", "emotion_9", "emotion"] if c in df_b.columns), None)
        if txt_col and sent_col:
            sub = pd.DataFrame({
                "text": df_b[txt_col].fillna("").astype(str),
                "sentiment": df_b[sent_col].fillna("Netral").astype(str).str.strip().str.capitalize(),
                "emotion": df_b[emo_col].fillna("Neutral").astype(str).str.strip().str.capitalize() if emo_col else "Neutral",
            })
            frames.append(sub)

    if os.path.exists(GOLD_AL_CSV):
        df_a = pd.read_csv(GOLD_AL_CSV)
        if {"cleaned_content", "gemini_sentiment", "gemini_emotion"}.issubset(df_a.columns):
            sub_a = pd.DataFrame({
                "text": df_a["cleaned_content"].fillna("").astype(str),
                "sentiment": df_a["gemini_sentiment"].fillna("Netral").astype(str).str.strip().str.capitalize(),
                "emotion": df_a["gemini_emotion"].fillna("Neutral").astype(str).str.strip().str.capitalize(),
            })
            frames.append(sub_a)

    if not frames:
        return pd.DataFrame(columns=["text", "sentiment", "emotion"])

    merged = pd.concat(frames, ignore_index=True)
    merged = merged[merged["text"].str.len() >= 10]
    merged = merged[merged["sentiment"].isin(SENT_MAP.keys())]
    merged["emotion"] = merged["emotion"].where(merged["emotion"].isin(EMO_MAP.keys()), "Neutral")
    merged["norm_key"] = merged["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    merged = merged.drop_duplicates(subset=["norm_key"], keep="last").drop(columns=["norm_key"]).reset_index(drop=True)
    return merged


def _fine_tune_single_task(
    df: pd.DataFrame,
    label_col: str,
    label_map: dict,
    prod_model_dir: str,
    base_fallback: str = "indobenchmark/indobert-base-p1",
    epochs: int = 3,
    max_length: int = 256,
) -> dict:
    import torch
    from torch import nn
    from torch.utils.data import Dataset, DataLoader
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    y_all = df[label_col].map(label_map).values
    texts_all = df["text"].tolist()

    vc = pd.Series(y_all).value_counts()
    strat = y_all if (vc.min() >= 2 and len(vc) > 1) else None
    t_train, t_val, y_train, y_val = train_test_split(
        texts_all, y_all, test_size=0.15, random_state=42, stratify=strat
    )

    source_dir = prod_model_dir if os.path.exists(os.path.join(prod_model_dir, "model.safetensors")) else base_fallback
    tokenizer = AutoTokenizer.from_pretrained(source_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        source_dir, num_labels=len(label_map), ignore_mismatched_sizes=True
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(2, (os.cpu_count() or 4) - 1))
    model.to(device)

    class _TxtDS(Dataset):
        def __init__(self, txts, lbls):
            self.enc = tokenizer(txts, truncation=True, padding=True, max_length=max_length)
            self.lbls = lbls

        def __len__(self):
            return len(self.lbls)

        def __getitem__(self, i):
            item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(int(self.lbls[i]), dtype=torch.long)
            return item

    train_loader = DataLoader(_TxtDS(t_train, y_train), batch_size=8, shuffle=True)
    val_loader = DataLoader(_TxtDS(t_val, y_val), batch_size=16, shuffle=False)

    counts = np.bincount(y_train, minlength=len(label_map)).astype(np.float32)
    weights = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
    weights = weights / weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-5, weight_decay=0.01)

    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            lbls = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            loss = criterion(logits, lbls)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
        print(f"  [{label_col}] Epoch {ep + 1}/{epochs} - loss={total_loss / max(1, len(train_loader)):.4f}")

    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in val_loader:
            lbls = batch.pop("labels").numpy()
            batch = {k: v.to(device) for k, v in batch.items()}
            p = torch.argmax(model(**batch).logits, dim=-1).cpu().numpy()
            preds.extend(p.tolist())
            trues.extend(lbls.tolist())

    acc = float(accuracy_score(trues, preds))
    f1 = float(f1_score(trues, preds, average="macro", zero_division=0))
    prec = float(precision_score(trues, preds, average="macro", zero_division=0))
    rec = float(recall_score(trues, preds, average="macro", zero_division=0))

    staging_dir = prod_model_dir + "_staging"
    if os.path.exists(staging_dir):
        shutil.rmtree(staging_dir, ignore_errors=True)
    os.makedirs(staging_dir, exist_ok=True)

    model.save_pretrained(staging_dir, safe_serialization=True)
    tokenizer.save_pretrained(staging_dir)

    metrics = {
        "accuracy": round(acc, 4),
        "macro_f1": round(f1, 4),
        "macro_precision": round(prec, 4),
        "macro_recall": round(rec, 4),
        "gold_samples_used": len(df),
        "max_length": max_length,
        "trained_at_wib": datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB"),
    }
    with open(os.path.join(staging_dir, "evaluation_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if f1 >= 0.55:
        bak_dir = prod_model_dir + "-prev-old"
        if os.path.exists(bak_dir):
            shutil.rmtree(bak_dir, ignore_errors=True)
        if os.path.exists(prod_model_dir):
            os.replace(prod_model_dir, bak_dir)
        os.replace(staging_dir, prod_model_dir)
        if os.path.exists(bak_dir):
            shutil.rmtree(bak_dir, ignore_errors=True)
        print(f"  [OK] Promoted new {label_col} model -> Acc={acc*100:.2f}%, Macro-F1={f1*100:.2f}%")
    else:
        shutil.rmtree(staging_dir, ignore_errors=True)
        print(f"  [SKIP] Validation Macro-F1 ({f1*100:.2f}%) di bawah ambang aman; model lama dipertahankan.")

    return metrics


def run_weekly_retraining(epochs: int = 3) -> dict:
    df = load_merged_gold_standard()
    print(f"[RETRAIN] Total sampel Gold Standard gabungan LII: {len(df):,} baris")
    if len(df) < 200:
        print("[RETRAIN] Sampel Gold Standard kurang dari 200 baris, lewati re-training.")
        return {}

    sent_metrics = _fine_tune_single_task(
        df, "sentiment", SENT_MAP, os.path.join(MODELS_DIR, "best_indobert_sentiment"), epochs=epochs
    )
    emo_metrics = _fine_tune_single_task(
        df, "emotion", EMO_MAP, os.path.join(MODELS_DIR, "best_indobert_emotion"), epochs=epochs
    )
    return {"sentiment": sent_metrics, "emotion": emo_metrics}
