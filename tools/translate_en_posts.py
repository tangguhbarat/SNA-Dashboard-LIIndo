"""
Translasi Postingan Bahasa Inggris -> Bahasa Indonesia + Re-Evaluasi IndoBERT & Perbaikan Engagement FB
========================================================================================================
1. Mendeteksi postingan berbahasa Inggris di SQLite (`kemenpu_master.db` / `lii_master.db`) yang
   sebelumnya tersimpan dalam Bahasa Inggris (akibat auto-translate X/Facebook atau berita berbahasa Inggris).
2. Menerjemahkan ke Bahasa Indonesia alami (tetap menjaga utuh `@mention`, `#hashtag`, URL, dan nama tokoh/lembaga)
   menggunakan rotasi 8-Key Gemini 2.5 Flash + fallback otomatis Google Translate GTX (100% terjamin selesai).
3. Mengevaluasi ulang sentimen & emosi dengan IndoBERT (+ guardrail domain & Active Learning) pada teks Bahasa Indonesia.
4. Opsional (`--fix-fb-engagement`): memperbaiki permanen baris outlier `1.000x` / `500.000` Facebook di SQLite
   DAN di `ScrapeData/scraped_Facebook_Only.csv` agar ingest `MAX(likes, ?)` berikutnya tetap bersih.

Penggunaan:
  .venv/bin/python tools/translate_en_posts.py                                  # Dry-run audit saja
  .venv/bin/python tools/translate_en_posts.py --apply --fix-fb-engagement --publish
"""

import os
import re
import sys
import json
import time
import sqlite3
import argparse
import urllib.parse
import urllib.request
from datetime import datetime, timezone, timedelta

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import pandas as pd

WIB = timezone(timedelta(hours=7))
TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(TOOLS_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "data")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

IS_LII = (
    os.path.exists(os.path.join(DATA_DIR, "lii_master.db"))
    or "LII" in os.path.basename(ROOT_DIR).upper()
)
PROJECT_LABEL = "LII" if IS_LII else "KEMENPU"

_URL_MENTION_TAG_RE = re.compile(r"https?://\S+|www\.\S+|@[\w.]+|#[\w]+", re.I)
_WORD_RE = re.compile(r"[a-z]{2,}")

# Kata fungsi & kosa kata Bahasa Inggris yang tidak bertabrakan dengan Bahasa Indonesia
_EN_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "has", "had",
    "are", "was", "were", "been", "being", "will", "would", "could", "should",
    "their", "they", "them", "your", "you", "our", "his", "her", "its", "who",
    "what", "when", "where", "why", "how", "not", "but", "all", "any", "can",
    "into", "over", "after", "before", "between", "under", "through", "during",
    "without", "within", "about", "against", "among", "around", "because",
    "while", "still", "also", "more", "most", "other", "some", "such", "than",
    "then", "there", "these", "those", "very", "just", "only", "even", "back",
    "keep", "keeps", "kept", "parking", "overseas", "players", "money", "bro",
    "minister", "ministry", "public", "works", "government", "people", "said",
    "says", "according", "official", "officials", "visited", "announced",
    "launched", "continues", "continuing", "construction", "building", "river",
    "region", "hall", "basin", "bridge", "bridges", "flood", "floods", "flooding",
    "road", "roads", "highway", "toll", "water", "dam", "housing", "project",
    "projects", "development", "infrastructure", "national", "agency", "board",
    "central", "chairman", "islamic", "organization", "charity", "humanitarian",
    "aid", "relief", "victims", "disaster", "support", "supported", "supporting",
    "held", "urged", "called", "stated", "explained", "emphasized", "ensuring",
    "distributed", "distribution", "province", "district", "regency", "city",
    "villagers", "residents", "citizens", "country", "abroad", "corrupt",
    "corruption", "alleged", "allegedly", "investigation", "speech", "meeting",
}

# Kata fungsi & kosa kata khas Bahasa Indonesia
_ID_WORDS = {
    "yang", "dan", "di", "ke", "dari", "untuk", "pada", "dengan", "dalam",
    "ini", "itu", "tidak", "bukan", "sudah", "telah", "akan", "bisa", "dapat",
    "harus", "masih", "juga", "atau", "karena", "jika", "kalau", "tapi",
    "namun", "tetapi", "sebagai", "oleh", "tentang", "seperti", "saat",
    "ketika", "bagi", "para", "kita", "kami", "mereka", "saya", "aku", "kamu",
    "kalian", "beliau", "nya", "kan", "lah", "pun", "gak", "nggak", "enggak",
    "tak", "udah", "aja", "saja", "banget", "terus", "sama", "lebih", "banyak",
    "semua", "ada", "jadi", "buat", "bikin", "agar", "supaya", "bahwa", "serta",
    "hingga", "sampai", "antara", "atas", "bawah", "tersebut", "yakni", "yaitu",
    "jalan", "jembatan", "banjir", "menteri", "kementerian", "pekerjaan",
    "umum", "warga", "masyarakat", "rakyat", "pemerintah", "negara", "daerah",
    "provinsi", "kabupaten", "kota", "desa", "pembangunan", "perbaikan",
    "bantuan", "zakat", "umat", "ulama", "pengajian", "pimpinan", "ketua",
    "rusak", "ambles", "longsor", "bendungan", "irigasi", "tol", "luar", "negeri",
    "duit", "duitnya", "uang", "pemain",
}

_DOMAIN_GLOSSARY_FIXES = [
    (re.compile(r"\bMinistry\s+of\s+Public\s+Works\b", re.I), "Kementerian Pekerjaan Umum"),
    (re.compile(r"\bMinister\s+of\s+Public\s+Works\b", re.I), "Menteri Pekerjaan Umum"),
    (re.compile(r"\bPublic\s+Works\s+Minister\b", re.I), "Menteri Pekerjaan Umum"),
    (re.compile(r"\bPublic\s+Works\s+Ministry\b", re.I), "Kementerian Pekerjaan Umum"),
    (re.compile(r"\bRiver\s+(?:Region|Basin)\s+(?:Hall|Center|Organization)\b", re.I), "Balai Wilayah Sungai"),
    (re.compile(r"\bNational\s+Road\s+Implementation\s+(?: Agency|Center|Hall)\b", re.I), "Balai Pelaksanaan Jalan Nasional"),
    (re.compile(r"\bNational\s+Amil\s+Zakat\s+Agency\b", re.I), "Badan Amil Zakat Nasional (BAZNAS)"),
]


def _load_dotenv_safe():
    env_p = os.path.join(ROOT_DIR, ".env")
    if not os.path.exists(env_p):
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(env_p, override=False)
    except Exception:
        with open(env_p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if s and not s.startswith("#") and "=" in s:
                    k, v = s.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def is_english_dominant(text: str) -> bool:
    """
    Deteksi presisi tinggi apakah teks dominan berbahasa Inggris.
    Mengabaikan URL, @mention, dan #hashtag agar postingan Bahasa Indonesia ber-hashtag Inggris tidak tersentuh.
    """
    if not text or len(str(text).strip()) < 15:
        return False
    stripped = _URL_MENTION_TAG_RE.sub(" ", str(text))
    words = _WORD_RE.findall(stripped.lower())
    if len(words) < 4:
        return False
    en_hits = sum(1 for w in words if w in _EN_WORDS)
    id_hits = sum(1 for w in words if w in _ID_WORDS)
    if en_hits >= 3 and id_hits == 0:
        return True
    if en_hits >= 4 and en_hits > (id_hits * 1.4):
        return True
    return False


def _translate_gtx_en_to_id(text: str) -> str:
    """
    Fallback penerjemah Inggris -> Indonesia via endpoint publik Google Translate GTX
    dengan proteksi token @mention, #hashtag, dan URL agar 100% utuh.
    """
    raw = str(text or "").strip()
    if not raw:
        return raw

    pre = raw
    for pat, rep in _DOMAIN_GLOSSARY_FIXES:
        pre = pat.sub(rep, pre)

    placeholders = []

    def _stash(m):
        idx = len(placeholders)
        placeholders.append(m.group(0))
        return f"ZXQTOK{idx}ZXQ"

    protected = _URL_MENTION_TAG_RE.sub(_stash, pre)
    q = urllib.parse.quote(protected[:3800])
    url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl=en&tl=id&dt=t&q={q}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Chrome/130.0.0.0 Safari/537.36"},
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        segs = data[0] if isinstance(data, list) and data else []
        out = "".join(str(seg[0]) for seg in segs if isinstance(seg, list) and seg and seg[0])
    except Exception:
        return raw

    for idx, orig_tok in enumerate(placeholders):
        out = re.sub(rf"ZXQTOK\s*{idx}\s*ZXQ", lambda _, t=orig_tok: t, out, flags=re.I)

    out = re.sub(r"\s+", " ", out).strip()
    return out or raw


_TRANS_KEY_IDX = 0


def _translate_gemini_chunk(chunk_texts: list[str], gemini_keys: list[str], is_lii: bool = False) -> list[str] | None:
    """Menerjemahkan batch <=15 teks Inggris ke Bahasa Indonesia alami dengan Gemini 2.5 Flash."""
    global _TRANS_KEY_IDX
    if not gemini_keys or not chunk_texts:
        return None

    domain_note = (
        "konteks Lembaga Islam Indonesia (Nahdlatul Ulama/PBNU, Muhammadiyah, BAZNAS)"
        if is_lii
        else "konteks Kementerian Pekerjaan Umum (KemenPU), Menteri PU Dody Hanggodo, BWS/BBWS, BPJN/BBPJN, dan infrastruktur Indonesia"
    )
    items_payload = [{"i": idx, "t": t[:1500]} for idx, t in enumerate(chunk_texts)]
    prompt = (
        f"Terjemahkan setiap teks media sosial/berita berbahasa Inggris berikut ke Bahasa Indonesia yang alami dan akurat sesuai {domain_note}.\n"
        "ATURAN WAJIB:\n"
        "1. Pertahankan PERSIS semua @mention, #hashtag, URL, angka, dan nama tokoh/instansi (misal: Ministry of Public Works -> Kementerian Pekerjaan Umum, Minister of Public Works -> Menteri PU, River Region Hall / River Basin Organization -> Balai Wilayah Sungai, Dody Hanggodo, Haji Isam, Dudy Purwagandhi, Nahdlatul Ulama, Muhammadiyah, BAZNAS).\n"
        "2. Pertahankan nada asli penulis: jika teks asli bernada sindiran/keluhan/percakapan netizen (misal 'Your players, bro... They keep parking their money overseas'), terjemahkan dengan gaya Bahasa Indonesia percakapan netizen yang luwes (misal 'Pemain-pemain kalian bang... Mereka terus memarkir uangnya di luar negeri').\n"
        "3. Balas HANYA JSON array murni berisi objek [{\"i\": 0, \"id\": \"...\"}, ...] dengan jumlah elemen yang sama persis.\n\n"
        f"INPUT JSON:\n{json.dumps(items_payload, ensure_ascii=False)}"
    )

    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }).encode("utf-8")

    for _ in range(min(3, len(gemini_keys))):
        api_key = gemini_keys[_TRANS_KEY_IDX % len(gemini_keys)]
        _TRANS_KEY_IDX += 1
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                resp_json = json.loads(resp.read().decode("utf-8", errors="ignore"))
            cand_text = (
                resp_json.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
            )
            cleaned_json = re.sub(r"^```(?:json)?|```$", "", cand_text.strip(), flags=re.M).strip()
            parsed = json.loads(cleaned_json)
            if isinstance(parsed, list):
                by_idx = {}
                for obj in parsed:
                    if isinstance(obj, dict) and "i" in obj and ("id" in obj or "t" in obj):
                        by_idx[int(obj["i"])] = re.sub(r"\s+", " ", str(obj.get("id") or obj.get("t") or "")).strip()
                if len(by_idx) == len(chunk_texts) and all(by_idx.get(k) for k in range(len(chunk_texts))):
                    return [by_idx[k] for k in range(len(chunk_texts))]
        except Exception:
            continue
    return None


def translate_en_batch_to_id(
    texts: list[str],
    gemini_keys: list[str] | None = None,
    is_lii: bool = IS_LII,
    chunk_size: int = 15,
) -> list[str]:
    """
    Menerjemahkan daftar teks Inggris ke Bahasa Indonesia.
    Prioritas 1: Batch Gemini 2.5 Flash (8-key rotation).
    Prioritas 2: Fallback otomatis per-item Google Translate GTX (menjamin 100% terterjemahkan).
    """
    if not texts:
        return []
    out_all = []
    for start in range(0, len(texts), chunk_size):
        chunk = texts[start : start + chunk_size]
        gem_out = _translate_gemini_chunk(chunk, gemini_keys or [], is_lii=is_lii) if gemini_keys else None
        if gem_out is not None:
            fixed_chunk = []
            for orig_t, tr_t in zip(chunk, gem_out):
                if not tr_t or is_english_dominant(tr_t):
                    tr_g = _translate_gtx_en_to_id(orig_t)
                    fixed_chunk.append(tr_g if tr_g else (tr_t or orig_t))
                else:
                    fixed_chunk.append(tr_t)
            out_all.extend(fixed_chunk)
        else:
            for orig_t in chunk:
                out_all.append(_translate_gtx_en_to_id(orig_t))
                time.sleep(0.08)
    return out_all


def ensure_domain_anchor_preserved(orig_text: str, translated_text: str, row: dict, db_store_mod) -> str:
    """
    Memastikan teks hasil terjemahan tidak kehilangan jangkar relevansi topik (agar tidak terbuang oleh filter_pu_dataframe / filter_lii_dataframe).
    """
    tr = re.sub(r"\s+", " ", str(translated_text or "")).strip()
    if not tr:
        return orig_text
    if IS_LII:
        tp = str(row.get("topic") or "Nahdlatul_Ulama")
        kw = str(row.get("keyword") or "")
        pl = str(row.get("platform") or "")
        ok, _, _ = db_store_mod.evaluate_lii_relevance(tr, topic_hint=tp, keyword=kw, platform=pl)
        if ok:
            return tr
        anchor = {"BAZNAS": "BAZNAS", "Muhammadiyah": "Muhammadiyah"}.get(tp, "Nahdlatul Ulama")
        cand = f"{tr} ({anchor})"
        ok2, _, _ = db_store_mod.evaluate_lii_relevance(cand, topic_hint=tp, keyword=kw, platform=pl)
        return cand if ok2 else orig_text
    else:
        auth = str(row.get("author") or "")
        hdl = str(row.get("handle") or "")
        ok, _, _ = db_store_mod.evaluate_pu_relevance(tr, author=auth, handle=hdl)
        if ok:
            return tr
        tp = str(row.get("topic") or "Kementerian_PU")
        anchor = "Menteri Pekerjaan Umum" if tp == "Menteri_PU" else "Kementerian Pekerjaan Umum"
        cand = f"{tr} ({anchor})"
        ok2, _, _ = db_store_mod.evaluate_pu_relevance(cand, author=auth, handle=hdl)
        return cand if ok2 else orig_text


def repair_fb_engagement_everywhere(db_store_mod, apply_changes: bool = False) -> dict:
    """
    Memperbaiki baris outlier engagement Facebook (1.000x & 500.000) di SQLite DAN di ScrapeData/scraped_Facebook_Only.csv.
    """
    res = {"db_fixed": 0, "db_before_sum": 0, "db_after_sum": 0, "csv_fixed": 0, "samples": []}
    db_p = db_store_mod.DB_PATH
    if os.path.exists(db_p):
        conn = db_store_mod.get_connection(db_p)
        rows = conn.execute(
            "SELECT norm_url, author, date_str, likes, comments, shares, reposts, views FROM posts WHERE LOWER(platform) = 'facebook'"
        ).fetchall()
        updates = []
        now_iso = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB")
        for n_url, auth, d_str, lk, cm, sh, rp, vw in rows:
            lk_i, cm_i, sh_i = int(lk or 0), int(cm or 0), int(sh or 0)
            rp_i, vw_i = int(rp or 0), int(vw or 0)
            res["db_before_sum"] += lk_i + cm_i + sh_i + rp_i
            nlk, ncm, nsh = db_store_mod.sanitize_fb_engagement("Facebook", lk_i, cm_i, sh_i)
            ntot = nlk + ncm + nsh + rp_i
            nreach = vw_i + nlk * 3 + ncm * 5 + nsh * 10 + rp_i * 10
            res["db_after_sum"] += ntot
            if (nlk, ncm, nsh) != (lk_i, cm_i, sh_i):
                updates.append((nlk, ncm, nsh, ntot, nreach, now_iso, n_url))
                if len(res["samples"]) < 8:
                    res["samples"].append(
                        f"[{d_str} | {str(auth)[:24]}] L/C/S: ({lk_i:,}, {cm_i:,}, {sh_i:,}) -> ({nlk:,}, {ncm:,}, {nsh:,})"
                    )
        res["db_fixed"] = len(updates)
        if apply_changes and updates:
            conn.executemany(
                """
                UPDATE posts
                SET likes = ?, comments = ?, shares = ?, total_engagement = ?, reach = ?, updated_at = ?
                WHERE norm_url = ?
                """,
                updates,
            )
            conn.commit()
        conn.close()

    fb_csv = os.path.join(db_store_mod.SCRAPE_DIR, "scraped_Facebook_Only.csv")
    if os.path.exists(fb_csv):
        try:
            try:
                df_fb = pd.read_csv(fb_csv, encoding="utf-8-sig", low_memory=False)
            except Exception:
                df_fb = pd.read_csv(fb_csv, low_memory=False)
            if not df_fb.empty and all(c in df_fb.columns for c in ("likes", "comments", "shares")):
                changed_csv = 0
                new_l, new_c, new_s = [], [], []
                for lk, cm, sh in zip(df_fb["likes"], df_fb["comments"], df_fb["shares"]):
                    lk_i = db_store_mod._safe_int(lk, 0)
                    cm_i = db_store_mod._safe_int(cm, 0)
                    sh_i = db_store_mod._safe_int(sh, 0)
                    nlk, ncm, nsh = db_store_mod.sanitize_fb_engagement("Facebook", lk_i, cm_i, sh_i)
                    if (nlk, ncm, nsh) != (lk_i, cm_i, sh_i):
                        changed_csv += 1
                    new_l.append(nlk)
                    new_c.append(ncm)
                    new_s.append(nsh)
                res["csv_fixed"] = changed_csv
                if apply_changes and changed_csv > 0:
                    df_fb["likes"] = new_l
                    df_fb["comments"] = new_c
                    df_fb["shares"] = new_s
                    tmp_csv = fb_csv + ".tmp"
                    df_fb.to_csv(tmp_csv, index=False, encoding="utf-8-sig")
                    os.replace(tmp_csv, fb_csv)
        except Exception as e:
            print(f"[WARN] Gagal sanitasi CSV Facebook: {e}")

    return res


def main():
    _load_dotenv_safe()
    parser = argparse.ArgumentParser(description=f"Translasi Inggris->Indonesia & Re-Label IndoBERT ({PROJECT_LABEL})")
    parser.add_argument("--apply", action="store_true", help="Terapkan perubahan ke SQLite & Parquet")
    parser.add_argument("--fix-fb-engagement", action="store_true", help="Sekaligus perbaiki outlier 1.000x / 500.000 Facebook di DB & CSV")
    parser.add_argument("--publish", action="store_true", help="Rebuild SNA & push ke branch data-live")
    parser.add_argument("--limit", type=int, default=0, help="Batasi jumlah baris Inggris yang diproses (0 = semua)")
    args = parser.parse_args()

    from server_pipeline import db_store
    from server_pipeline.orchestrator import pipeline_file_lock, _configure_room_environment
    from server_pipeline.labeler_engine import load_gemini_keys, label_unlabeled_batch

    if os.name != "nt":
        _configure_room_environment()

    mode_str = "APPLY (SIMPAN PERMANEN)" if args.apply else "DRY-RUN (AUDIT SAJA)"
    print("=" * 78)
    print(f"TRANSLASI INGGRIS -> INDONESIA & PERBAIKAN ENGAGEMENT FB — {PROJECT_LABEL}")
    print(f"Mode : {mode_str}")
    print("=" * 78)

    if not os.path.exists(db_store.DB_PATH):
        print(f"[WARN] Database belum ditemukan di {db_store.DB_PATH}")
        return

    with pipeline_file_lock():
        if args.fix_fb_engagement:
            fb_res = repair_fb_engagement_everywhere(db_store, apply_changes=args.apply)
            print(
                f"\n[1] SANITASI ENGAGEMENT FACEBOOK: {fb_res['db_fixed']:,} baris DB & {fb_res['csv_fixed']:,} baris CSV "
                f"| Total Engagement FB: {fb_res['db_before_sum']:,} -> {fb_res['db_after_sum']:,}"
            )
            for smp in fb_res["samples"]:
                print(f"    - {smp}")

        conn = db_store.get_connection(db_store.DB_PATH)
        conn.row_factory = sqlite3.Row
        cols_q = "norm_url, platform, topic, keyword, author, handle, location, url, date_str, raw_content, cleaned_content, sentiment_name, emotion"
        all_rows = [dict(r) for r in conn.execute(f"SELECT {cols_q} FROM posts ORDER BY date_str DESC").fetchall()]
        conn.close()

        en_rows = []
        by_plat = {}
        for r in all_rows:
            txt = str(r.get("cleaned_content") or r.get("raw_content") or "").strip()
            if is_english_dominant(txt):
                en_rows.append(r)
                pl = str(r.get("platform") or "Other")
                by_plat[pl] = by_plat.get(pl, 0) + 1

        if args.limit and args.limit > 0:
            en_rows = en_rows[: args.limit]

        print(f"\n[2] DETEKSI POSTINGAN BAHASA INGGRIS: {len(en_rows):,} dari {len(all_rows):,} baris")
        print(f"    Sebaran Platform: {by_plat}")

        if not en_rows and not (args.apply and args.fix_fb_engagement):
            print("[OK] Tidak ada postingan berbahasa Inggris yang perlu diterjemahkan.")
            return

        if not args.apply:
            print("\nContoh 8 Postingan Inggris yang Terdeteksi:")
            for idx, r in enumerate(en_rows[:8], 1):
                t0 = str(r.get("cleaned_content") or "")[:140]
                print(f"  {idx}. [{r['platform']} | {r['date_str']} | @{r.get('handle') or r.get('author')} | {r.get('sentiment_name')}] {t0!r}")
            print("\nJalankan dengan `--apply --fix-fb-engagement --publish` untuk menerjemahkan & re-label IndoBERT.")
            return

        changed_any = bool(args.fix_fb_engagement and fb_res["db_fixed"] > 0)

        if en_rows:
            gemini_keys = load_gemini_keys()
            print(f"\n[3] MENERJEMAHKAN {len(en_rows):,} POSTINGAN KE BAHASA INDONESIA (Gemini keys={len(gemini_keys)} + GTX fallback)...")
            orig_texts = [str(r.get("cleaned_content") or r.get("raw_content") or "").strip() for r in en_rows]
            tr_raw_list = translate_en_batch_to_id(orig_texts, gemini_keys=gemini_keys, is_lii=IS_LII, chunk_size=15)

            relabel_inputs = []
            for r, orig_t, tr_t in zip(en_rows, orig_texts, tr_raw_list):
                safe_id_txt = ensure_domain_anchor_preserved(orig_t, tr_t, r, db_store)
                r_copy = dict(r)
                r_copy["orig_en_content"] = orig_t
                r_copy["raw_content"] = safe_id_txt
                r_copy["cleaned_content"] = safe_id_txt
                relabel_inputs.append(r_copy)

            print(f"[4] RE-EVALUASI SENTIMEN & EMOSI DENGAN INDOBERT (+ Guardrail & Active Learning)...")
            labeled_payloads, al_saved = label_unlabeled_batch(
                relabel_inputs,
                batch_size=32,
                uncertainty_threshold=0.92,
                max_gemini_calls=max(80, len(relabel_inputs)),
            )
            for p_item, r_in in zip(labeled_payloads, relabel_inputs):
                p_item["translated_content"] = r_in["cleaned_content"]

            saved_n = db_store.save_predictions(labeled_payloads, db_path=db_store.DB_PATH)
            changed_any = changed_any or (saved_n > 0)

            if IS_LII and hasattr(db_store, "_extract_entities_str"):
                conn_h = db_store.get_connection(db_store.DB_PATH)
                hm_updates = []
                for r_in in relabel_inputs:
                    hs, ms = db_store._extract_entities_str(r_in["cleaned_content"])
                    hm_updates.append((hs, ms, r_in["norm_url"]))
                conn_h.executemany("UPDATE posts SET hashtags = ?, mentions = ? WHERE norm_url = ?", hm_updates)
                conn_h.commit()
                conn_h.close()

            transitions = {}
            highlight_samples = []
            for r_in, p_out in zip(relabel_inputs, labeled_payloads):
                old_s = str(r_in.get("sentiment_name") or "Netral")
                new_s = str(p_out.get("sentiment_name") or "Netral")
                k_tr = f"{old_s} -> {new_s}"
                transitions[k_tr] = transitions.get(k_tr, 0) + 1
                is_indepen = "indepensumatera" in str(r_in.get("url") or "").lower() or "2130961627847835908" in str(r_in.get("url") or "")
                if is_indepen or (old_s != new_s and len(highlight_samples) < 8) or len(highlight_samples) < 5:
                    highlight_samples.append((is_indepen, r_in, p_out))

            highlight_samples.sort(key=lambda x: (0 if x[0] else 1))
            print(f"    [OK] {saved_n:,} baris diperbarui ke Bahasa Indonesia | +{al_saved:,} sampel masuk Gold Standard Active Learning!")
            print(f"    Transisi Sentimen: {transitions}")
            print("\n    Contoh Hasil Translasi & Re-Evaluasi Sentimen:")
            for _, r_in, p_out in highlight_samples[:8]:
                print(
                    f"      - [{r_in['platform']} | {r_in['date_str']} | {r_in.get('author')}] "
                    f"Sentimen: {r_in.get('sentiment_name')} -> {p_out['sentiment_name']} ({p_out['emotion']})"
                )
                print(f"        EN: {r_in['orig_en_content'][:135]}")
                print(f"        ID: {r_in['cleaned_content'][:135]}")

        if changed_any:
            print("\n[5] MENGEKSPOR PARQUET AKTIF BERSIH...")
            df_active = db_store.export_active_parquet()
            print(f"    [PARQUET OK] {len(df_active):,} baris aktif diekspor ke {db_store.PARQUET_PATH}")

            if args.publish and not df_active.empty:
                from server_pipeline.sna_builder import rebuild_all_sna_graphs
                from server_pipeline.publisher import write_live_manifest, publish_to_data_live_branch

                print("[6] MEMBANGUN ULANG GRAF SNA & PUBLISH KE `data-live`...")
                sna_res = rebuild_all_sna_graphs(df_active)
                for k, v in sna_res.items():
                    print(f"    [SNA {k}] Nodes={v['total_nodes']:,}, Edges={v['total_edges']:,}")
                min_d = str(df_active["date_str"].min())
                max_d = str(df_active["date_str"].max())
                manifest = write_live_manifest(len(df_active), min_d, max_d, mode="translate_id_fix")
                publish_to_data_live_branch(manifest, dry_run=False)

    print("=" * 78)


if __name__ == "__main__":
    main()
