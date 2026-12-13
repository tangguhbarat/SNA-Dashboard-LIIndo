"""
Batch IndoBERT CPU Inference + LII Guardrail + 8-Key Gemini Active Learning
===========================================================================
1. Runs fast batched CPU inference (`batch_size=32`, `max_length=256`) on unlabeled rows.
2. Applies `correct_sentiment` & `align_emotion_valence_9class` guardrails for LII
   (Nahdlatul Ulama, Muhammadiyah, BAZNAS).
3. Routes uncertain/ambiguous posts (`confidence < 0.78`) to Gemini 2.5 Flash
   rotating across `GEMINI_API_KEY`..`GEMINI_API_KEY_8` and saves verified labels
   into `data/gold_standard_active_learning.csv` for weekly Sunday re-training!
"""

import os
import re
import json
import urllib.request
import urllib.error
import numpy as np

from src.sentiment_corrector import correct_sentiment, align_emotion_valence_9class
from src.tab_sentiment_drilldown import extract_affected_region, extract_issue_category
from src.indobert_engine import get_indobert_models, SENT_LABEL_MAP, EMO_LABEL_MAP
from server_pipeline.db_store import append_active_learning_sample

VALID_SENTIMENTS = {"Negatif": 0, "Netral": 1, "Positif": 2}
VALID_EMOTIONS = {
    "Trust", "Anticipation", "Joy", "Disgust",
    "Fear", "Sadness", "Anger", "Surprise", "Neutral",
}
EMO_VALENCE_MAP = {
    "Joy": "Positif", "Trust": "Positif", "Anticipation": "Positif",
    "Anger": "Negatif", "Fear": "Negatif", "Disgust": "Negatif", "Sadness": "Negatif",
    "Surprise": "Netral", "Neutral": "Netral",
}


def load_gemini_keys() -> list:
    keys = []
    for k_name in [
        "GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3", "GEMINI_API_KEY_4",
        "GEMINI_API_KEY_5", "GEMINI_API_KEY_6", "GEMINI_API_KEY_7", "GEMINI_API_KEY_8",
    ]:
        val = (os.environ.get(k_name) or "").strip()
        if val and val not in keys:
            keys.append(val)
    return keys


_GEMINI_KEY_IDX = 0


def arbitrate_with_gemini(text: str, topic: str, gemini_keys: list) -> dict | None:
    """
    Queries Gemini 2.5 Flash via REST (zero extra SDK needed) with automatic 8-key rotation
    to resolve low-confidence / sarcastic / complex LII (NU, Muhammadiyah, BAZNAS) posts.
    """
    global _GEMINI_KEY_IDX
    if not gemini_keys or not text.strip():
        return None

    prompt = (
        "Anda adalah anotator ahli opini publik Lembaga Islam Indonesia: Nahdlatul Ulama (NU/PBNU), Muhammadiyah, dan BAZNAS.\n"
        "Klasifikasikan teks media sosial/berita berikut ke dalam:\n"
        "1. sentiment: pilih TEPAT SATU dari ['Positif', 'Netral', 'Negatif']\n"
        "   - Negatif: kritik keras, dugaan korupsi/penyelewengan dana zakat/tambang, konflik internal/ricuh muktamar, sindiran/sarkasme terhadap elit ormas, kekecewaan jamaah.\n"
        "   - Positif: apresiasi penyaluran zakat/bantuan kemanusiaan BAZNAS/LAZISNU/LAZISMU, keteladanan ulama, doa tulus kebaikan umat, capaian pendidikan/kesehatan/ekonomi syariah.\n"
        "   - Netral: berita informatif objektif, jadwal pengajian/muktamar/penetapan kalender hijriah tanpa muatan emosi pro/kontra.\n"
        "2. emotion: pilih TEPAT SATU dari ['Trust', 'Anticipation', 'Joy', 'Disgust', 'Fear', 'Sadness', 'Anger', 'Surprise', 'Neutral']\n"
        "   (Wajib selaras: jika Negatif pilih Anger/Disgust/Fear/Sadness; jika Positif pilih Trust/Joy/Anticipation; jika Netral pilih Neutral/Anticipation/Surprise).\n"
        "3. reason: alasan singkat 1 kalimat.\n\n"
        f"Lembaga/Topik: {topic}\n"
        f"Teks: {text[:1200]}\n\n"
        "Balas HANYA JSON murni: {\"sentiment\": \"...\", \"emotion\": \"...\", \"reason\": \"...\"}"
    )

    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }).encode("utf-8")

    for _ in range(min(3, len(gemini_keys))):
        api_key = gemini_keys[_GEMINI_KEY_IDX % len(gemini_keys)]
        _GEMINI_KEY_IDX += 1
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                resp_json = json.loads(resp.read().decode("utf-8", errors="ignore"))
            cand_text = (
                resp_json.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
            )
            parsed = json.loads(re.sub(r"^```(?:json)?|```$", "", cand_text.strip(), flags=re.M).strip())
            s_val = str(parsed.get("sentiment", "")).strip().capitalize()
            e_val = str(parsed.get("emotion", "")).strip().capitalize()
            if s_val in VALID_SENTIMENTS and e_val in VALID_EMOTIONS:
                return {
                    "sentiment": s_val,
                    "emotion": e_val,
                    "reason": str(parsed.get("reason", ""))[:200],
                }
        except Exception:
            continue
    return None


def label_unlabeled_batch(
    rows: list,
    batch_size: int = 32,
    uncertainty_threshold: float = 0.78,
    max_gemini_calls: int = 25,
) -> tuple[list, int]:
    """
    Labels a list of unlabeled post dicts from SQLite.
    Returns `(labeled_payloads, active_learning_saved_count)`.
    """
    if not rows:
        return [], 0

    models = get_indobert_models()
    gemini_keys = load_gemini_keys()
    texts = [str(r.get("raw_content") or r.get("cleaned_content") or "") for r in rows]
    translated_map = {}
    try:
        from server_pipeline import db_store as _dbs
        from tools.translate_en_posts import (
            is_english_dominant,
            translate_en_batch_to_id,
            ensure_domain_anchor_preserved,
        )
        en_idx = [idx for idx, t in enumerate(texts) if is_english_dominant(t)]
        if en_idx:
            en_src = [texts[idx] for idx in en_idx]
            id_out = translate_en_batch_to_id(en_src, gemini_keys=gemini_keys, is_lii=True)
            for idx, tr_t in zip(en_idx, id_out):
                safe_t = ensure_domain_anchor_preserved(texts[idx], tr_t, rows[idx], _dbs)
                if safe_t and safe_t != texts[idx]:
                    texts[idx] = safe_t
                    translated_map[idx] = safe_t
    except Exception:
        pass

    raw_sents = ["Netral"] * len(rows)
    raw_sent_confs = [0.65] * len(rows)
    raw_sent_pols = [0.0] * len(rows)
    raw_emos = ["Neutral"] * len(rows)
    raw_emo_confs = [0.65] * len(rows)

    if models is not None and "sentiment" in models and "emotion" in models:
        import torch
        s_tok, s_mod = models["sentiment"]
        e_tok, e_mod = models["emotion"]

        for start in range(0, len(texts), batch_size):
            chunk = [t[:1500] if t.strip() else "netral" for t in texts[start : start + batch_size]]
            with torch.no_grad():
                s_inp = s_tok(chunk, return_tensors="pt", truncation=True, padding=True, max_length=256)
                s_probs = torch.softmax(s_mod(**s_inp).logits, dim=-1).cpu().numpy()

                e_inp = e_tok(chunk, return_tensors="pt", truncation=True, padding=True, max_length=256)
                e_probs = torch.softmax(e_mod(**e_inp).logits, dim=-1).cpu().numpy()

            for j in range(len(chunk)):
                idx = start + j
                sp = s_probs[j]
                s_id = int(np.argmax(sp))
                raw_sents[idx] = SENT_LABEL_MAP.get(s_id, "Netral")
                raw_sent_confs[idx] = float(sp[s_id])
                raw_sent_pols[idx] = round(float(sp[2] - sp[0]), 4)

                ep = e_probs[j]
                e_id = int(np.argmax(ep))
                raw_emos[idx] = EMO_LABEL_MAP.get(e_id, "Neutral")
                raw_emo_confs[idx] = float(ep[e_id])

    results = []
    gemini_used = 0
    al_saved = 0

    for i, r in enumerate(rows):
        txt = texts[i]
        r_sent = raw_sents[i]
        r_conf = raw_sent_confs[i]
        r_pol = raw_sent_pols[i]
        r_emo = raw_emos[i]
        e_conf = raw_emo_confs[i]

        # 1. Domain Guardrail Post-Processing
        sent_corr, _, pol_corr, guard_reason = correct_sentiment(txt, r_sent, r_pol)
        final_sent = sent_corr if guard_reason else r_sent
        final_score = pol_corr if guard_reason else r_pol
        final_emo = align_emotion_valence_9class(txt, final_sent, r_emo)

        # 2. Active Learning Uncertainty Check -> Gemini 2.5 Flash Arbitrator
        is_uncertain = (r_conf < uncertainty_threshold and not guard_reason) or (
            len(txt.split()) >= 35 and r_conf < 0.85 and not guard_reason
        )
        if is_uncertain and gemini_keys and gemini_used < max_gemini_calls:
            gem_res = arbitrate_with_gemini(txt, r.get("topic", "Nahdlatul_Ulama"), gemini_keys)
            gemini_used += 1
            if gem_res is not None:
                g_sent = gem_res["sentiment"]
                g_pol_seed = 0.85 if g_sent == "Positif" else (-0.85 if g_sent == "Negatif" else 0.0)
                g_corr, _, g_score, g_rsn = correct_sentiment(txt, g_sent, g_pol_seed)
                g_sent_checked = g_corr if g_rsn else g_sent
                g_emo_checked = align_emotion_valence_9class(txt, g_sent_checked, gem_res["emotion"])
                final_sent = g_sent_checked
                final_score = g_score if g_rsn else g_pol_seed
                final_emo = g_emo_checked
                e_conf = max(e_conf, 0.90)

                if append_active_learning_sample({
                    "platform": r.get("platform", ""),
                    "topic": r.get("topic", "Nahdlatul_Ulama"),
                    "cleaned_content": txt,
                    "gemini_sentiment": final_sent,
                    "gemini_emotion": final_emo,
                    "indobert_raw_sentiment": r_sent,
                    "indobert_confidence": r_conf,
                    "reason": gem_res.get("reason", ""),
                }):
                    al_saved += 1

        if final_score == 0.0 and final_sent != "Netral":
            final_score = 0.80 if final_sent == "Positif" else -0.80

        loc_raw = str(r.get("location") or "").strip()
        if loc_raw.lower() in ("nan", "none"):
            loc_raw = ""
        reg_detected = extract_affected_region(txt)
        if reg_detected == "Nasional / Terpusat" and loc_raw:
            reg_detected = extract_affected_region(loc_raw)

        results.append({
            "norm_url": r["norm_url"],
            "translated_content": translated_map.get(i),
            "raw_indobert_sentiment": r_sent,
            "predicted_sentiment": final_sent,
            "sentiment_name": final_sent,
            "sentiment_label": VALID_SENTIMENTS.get(final_sent, 1),
            "sentiment_score": round(float(final_score), 4),
            "emotion": final_emo,
            "emotion_9": final_emo,
            "emotion_confidence": round(float(e_conf), 4),
            "emotion_sentiment": EMO_VALENCE_MAP.get(final_emo, final_sent),
            "detected_region": reg_detected,
            "issue_category": extract_issue_category(txt),
        })

    return results, al_saved
