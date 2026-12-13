"""
Transactional SQLite Master Warehouse (`data/lii_master.db`)
============================================================
- Seeds automatically from existing `data/enriched_corpus_for_sna.parquet` (138,712+ rows)
- Deduplicates scraped multi-platform CSVs by normalized URL (`norm_url`)
- Preserves query IDs for YouTube (`?v=...`) & Facebook (`?story_fbid=...`)
- Tracks unlabeled new rows (`is_labeled = 0`) for fast 30-minute IndoBERT labeling
- Appends Gemini-verified uncertain samples to `data/gold_standard_active_learning.csv`
- Exports ZSTD-compressed `data/enriched_corpus_for_sna.parquet` (~34 MB, <100 MB GitHub limit)
"""

import os
import re
import csv
import hashlib
import sqlite3
from datetime import datetime, timezone, timedelta
import pandas as pd

WIB = timezone(timedelta(hours=7))

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT_DIR, "data")
SCRAPE_DIR = os.path.join(ROOT_DIR, "ScrapeData")
DB_PATH = os.path.join(DATA_DIR, "lii_master.db")
PARQUET_PATH = os.path.join(DATA_DIR, "enriched_corpus_for_sna.parquet")
ACTIVE_LEARNING_CSV = os.path.join(DATA_DIR, "gold_standard_active_learning.csv")

CANONICAL_TOPICS = ("Nahdlatul_Ulama", "Muhammadiyah", "BAZNAS")
LEGACY_TOPIC_MAP = {
    "Nahdlatul_Ulama": "Nahdlatul_Ulama",
    "Banom_dan_Warga_NU": "Nahdlatul_Ulama",
    "Program_dan_Ekonomi_NU": "Nahdlatul_Ulama",
    "Muhammadiyah": "Muhammadiyah",
    "BAZNAS": "BAZNAS",
    "BAZNAS_Lembaga": "BAZNAS",
    "Kelembagaan_BAZNAS": "BAZNAS",
    "Zakat_dan_Program_BAZNAS": "BAZNAS",
    "Program_dan_Penyaluran_BAZNAS": "BAZNAS",
    "Layanan_dan_Akuntabilitas_BAZNAS": "BAZNAS",
    "Layanan_dan_Digitalisasi_Zakat": "BAZNAS",
}

PARQUET_COLUMNS = [
    "post_id", "platform", "topic", "keyword", "user_id", "author", "handle", "location", "url",
    "raw_content", "cleaned_content", "hashtags", "mentions", "emojis",
    "created_at", "date", "date_str", "year_month",
    "likes", "comments", "shares", "reposts", "views", "total_engagement", "reach",
    "raw_indobert_sentiment", "predicted_sentiment", "sentiment_name",
    "sentiment_label", "sentiment_score", "emotion", "emotion_9",
    "emotion_confidence", "emotion_sentiment", "detected_region", "issue_category",
]

MENTION_RE = re.compile(r"@([A-Za-z0-9_.]{2,35})")
HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]{2,50})")


def normalize_lii_topic(raw_topic: str, keyword: str = "", text: str = "") -> str:
    t = str(raw_topic or "").strip()
    if t in LEGACY_TOPIC_MAP:
        return LEGACY_TOPIC_MAP[t]
    comb = f"{keyword or ''} {text or ''}".lower()
    if re.search(r"\b(?:baznas|baznaz|badan\s+amil\s+zakat)\b", comb):
        return "BAZNAS"
    if re.search(r"\b(?:muhammadiyah|aisyiyah|lazismu|pemuda\s+muhammadiyah|imm\s+muhammadiyah|amal\s+usaha)\b", comb):
        return "Muhammadiyah"
    if re.search(r"\b(?:nahdlatul\s+ulama|pbnu|pwnu|pcnu|nahdliyin|gp\s+ansor|banser|muslimat\s+nu|lazisnu|fatayat|ormas\s+nu|warga\s+nu)\b", comb):
        return "Nahdlatul_Ulama"
    return ""


def normalize_url_key(url: str, raw_content: str = "", author: str = "", platform: str = "", post_id: str = "") -> str:
    from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode

    u = str(url or "").strip()
    if u and u.lower() not in ("nan", "none", "null", "#") and len(u) > 10:
        u_clean = u.replace("/photo/", "/video/")
        try:
            parts = urlsplit(u_clean)
            drop_params = {"fbclid", "igsh", "igshid", "si", "feature", "ref", "refsrc", "_rdr"}
            kept_q = [
                (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=False)
                if not k.lower().startswith("utm_") and k.lower() not in drop_params
            ]
            rebuilt = urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), urlencode(kept_q), ""))
            if len(rebuilt) > 12:
                return rebuilt
        except Exception:
            return u_clean.rstrip("/").lower()

    sig = f"{platform}|{post_id}|{author}|{re.sub(r'\\s+', ' ', str(raw_content or '').strip())[:200]}".lower()
    return "hash://" + hashlib.sha1(sig.encode("utf-8", errors="ignore")).hexdigest()


def _safe_int(val, default=0) -> int:
    try:
        if pd.isna(val):
            return default
        s = str(val).strip().replace(",", "")
        if not s:
            return default
        return max(0, min(500_000_000, int(float(s))))
    except Exception:
        return default


def _safe_float(val, default=0.0) -> float:
    try:
        if pd.isna(val):
            return default
        return float(val)
    except Exception:
        return default


def _extract_entities_str(text: str, existing_hashtags: str = "", existing_mentions: str = "") -> tuple[str, str]:
    h_str = str(existing_hashtags or "").strip()
    m_str = str(existing_mentions or "").strip()
    if h_str.lower() in ("nan", "none"):
        h_str = ""
    if m_str.lower() in ("nan", "none"):
        m_str = ""
    if not h_str and text:
        tags = ["#" + h.lower() for h in HASHTAG_RE.findall(text)]
        if tags:
            h_str = " ".join(dict.fromkeys(tags))
    if not m_str and text:
        ments = [m.lower() for m in MENTION_RE.findall(text)]
        if ments:
            m_str = ",".join(dict.fromkeys(ments))
    return h_str, m_str


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=60.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS posts (
            norm_url TEXT PRIMARY KEY,
            post_id TEXT DEFAULT '',
            platform TEXT,
            topic TEXT,
            keyword TEXT,
            user_id TEXT,
            author TEXT,
            handle TEXT,
            location TEXT DEFAULT '',
            url TEXT,
            raw_content TEXT,
            cleaned_content TEXT,
            hashtags TEXT DEFAULT '',
            mentions TEXT DEFAULT '',
            emojis TEXT DEFAULT '',
            created_at TEXT,
            likes INTEGER DEFAULT 0,
            comments INTEGER DEFAULT 0,
            shares INTEGER DEFAULT 0,
            reposts INTEGER DEFAULT 0,
            views INTEGER DEFAULT 0,
            total_engagement INTEGER DEFAULT 0,
            raw_indobert_sentiment TEXT DEFAULT 'Netral',
            predicted_sentiment TEXT DEFAULT 'Netral',
            sentiment_name TEXT DEFAULT 'Netral',
            sentiment_label INTEGER DEFAULT 1,
            sentiment_score REAL DEFAULT 0.0,
            emotion TEXT DEFAULT 'Neutral',
            emotion_9 TEXT DEFAULT 'Neutral',
            emotion_confidence REAL DEFAULT 0.0,
            emotion_sentiment TEXT DEFAULT 'Netral',
            date_str TEXT,
            year_month TEXT,
            reach INTEGER DEFAULT 0,
            detected_region TEXT DEFAULT 'Nasional / Terpusat',
            issue_category TEXT DEFAULT 'Isu Umum Kelembagaan Islam',
            is_labeled INTEGER DEFAULT 0,
            updated_at TEXT
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_lii_posts_labeled ON posts(is_labeled);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_lii_posts_date ON posts(date_str);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_lii_posts_platform ON posts(platform);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_lii_posts_topic ON posts(topic);")
    existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(posts)").fetchall()}
    if "location" not in existing_cols:
        conn.execute("ALTER TABLE posts ADD COLUMN location TEXT DEFAULT '';")
    conn.execute(
        """
        UPDATE posts SET location = ''
        WHERE location != '' AND (
            LOWER(TRIM(location)) IN ('locations', 'lokasi', 'explore', 'instagram', 'khutbah jumat', 'khutbah jumat bahasa jawa', 'menteri lh', 'mui', 'ahli ugm', 'mengurai akar kehancuran mu')
            OR (platform = 'News' AND LENGTH(location) > 26)
        );
        """
    )
    conn.commit()
    return conn


def seed_from_parquet_if_empty(db_path: str = DB_PATH, parquet_path: str = PARQUET_PATH) -> int:
    """Imports existing enriched_corpus_for_sna.parquet on first initialization."""
    conn = get_connection(db_path)
    cur = conn.cursor()
    existing_cnt = cur.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
    if existing_cnt > 0 or not os.path.exists(parquet_path):
        conn.close()
        return existing_cnt

    df = pd.read_parquet(parquet_path)
    now_iso = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB")

    # Pre-compute region & issue in vectorized batch if missing from historical parquet
    has_reg = "detected_region" in df.columns
    has_iss = "issue_category" in df.columns
    if not has_reg or not has_iss:
        try:
            from src.tab_sentiment_drilldown import classify_regions_and_issues_series
            reg_s, iss_s = classify_regions_and_issues_series(df["cleaned_content"].fillna(""))
            if not has_reg:
                df["detected_region"] = reg_s
            if not has_iss:
                df["issue_category"] = iss_s
        except Exception:
            if not has_reg:
                df["detected_region"] = "Nasional / Terpusat"
            if not has_iss:
                df["issue_category"] = "Isu Umum Kelembagaan Islam"

    records = []
    for row in df.to_dict("records"):
        url_str = str(row.get("url", "") or "").strip()
        raw_c = str(row.get("raw_content") or row.get("cleaned_content") or row.get("content") or "").strip()
        clean_c = str(row.get("cleaned_content") or raw_c).strip()
        if len(clean_c) < 3:
            continue

        plat = str(row.get("platform", "Other") or "Other").strip()
        auth = str(row.get("author", "anonim") or "anonim").strip()
        pid = str(row.get("post_id", "") or "").strip()
        norm_u = normalize_url_key(url_str, raw_c, auth, plat, pid)

        kw_str = str(row.get("keyword", "") or "")
        topic_norm = normalize_lii_topic(row.get("topic", ""), kw_str, clean_c) or "Nahdlatul_Ulama"

        d_str = str(row.get("date_str", "") or "").strip()[:10]
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", d_str):
            m = re.search(r"(\d{4}-\d{2}-\d{2})", str(row.get("created_at", "") or str(row.get("date", ""))))
            d_str = m.group(1) if m else datetime.now(WIB).strftime("%Y-%m-%d")
        ym_str = d_str[:7]

        likes = _safe_int(row.get("likes", 0))
        comments = _safe_int(row.get("comments", 0))
        shares = _safe_int(row.get("shares", 0))
        reposts = _safe_int(row.get("reposts", 0))
        views = _safe_int(row.get("views", 0))
        tot_eng = likes + comments + shares + reposts
        reach = views + likes * 3 + comments * 5 + shares * 10 + reposts * 10

        sent_name = str(row.get("sentiment_name") or row.get("predicted_sentiment") or "Netral")
        emo_name = str(row.get("emotion") or row.get("emotion_9") or "Neutral")
        h_str, m_str = _extract_entities_str(raw_c, row.get("hashtags", ""), row.get("mentions", ""))
        emj_str = str(row.get("emojis", "") or "")
        if emj_str.lower() in ("nan", "none"):
            emj_str = ""

        loc_seed = str(row.get("location", "") or "").strip()
        if loc_seed.lower() in ("nan", "none"):
            loc_seed = ""

        records.append((
            norm_u,
            pid,
            plat,
            topic_norm,
            kw_str,
            str(row.get("user_id", "") or ""),
            auth,
            str(row.get("handle", "") or ""),
            loc_seed,
            url_str,
            raw_c,
            clean_c,
            h_str,
            m_str,
            emj_str,
            str(row.get("created_at", f"{d_str} 12:00:00 WIB") or f"{d_str} 12:00:00 WIB"),
            likes, comments, shares, reposts, views, tot_eng,
            str(row.get("raw_indobert_sentiment") or sent_name),
            sent_name,
            sent_name,
            _safe_int(row.get("sentiment_label", 1), default=1),
            _safe_float(row.get("sentiment_score", 0.0)),
            emo_name,
            emo_name,
            _safe_float(row.get("emotion_confidence", 0.85)),
            str(row.get("emotion_sentiment") or sent_name),
            d_str,
            ym_str,
            reach,
            str(row.get("detected_region") or "Nasional / Terpusat"),
            str(row.get("issue_category") or "Isu Umum Kelembagaan Islam"),
            1,
            now_iso,
        ))

    conn.executemany(
        """
        INSERT OR IGNORE INTO posts (
            norm_url, post_id, platform, topic, keyword, user_id, author, handle, location, url,
            raw_content, cleaned_content, hashtags, mentions, emojis, created_at,
            likes, comments, shares, reposts, views, total_engagement,
            raw_indobert_sentiment, predicted_sentiment, sentiment_name, sentiment_label,
            sentiment_score, emotion, emotion_9, emotion_confidence, emotion_sentiment,
            date_str, year_month, reach, detected_region, issue_category, is_labeled, updated_at
        ) VALUES (
            ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
        )
        """,
        records,
    )
    conn.commit()
    final_cnt = cur.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
    conn.close()
    return final_cnt


PLATFORM_CSV_MAP = {
    "News": "scraped_News_Only.csv",
    "Twitter": "scraped_Twitter_Only.csv",
    "Facebook": "scraped_Facebook_Only.csv",
    "Instagram": "scraped_Instagram_Only.csv",
    "Threads": "scraped_Threads_Only.csv",
    "YouTube": "scraped_YouTube_Only.csv",
    "TikTok": "scraped_TikTok_Only.csv",
}


def _get_lii_relevance_fn():
    tools_dir = os.path.join(ROOT_DIR, "tools")
    if os.path.isdir(tools_dir):
        import sys
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
    try:
        from relevance_filter import classify_lii_relevance
        return classify_lii_relevance
    except Exception:
        return None


def evaluate_lii_relevance(text: str, topic_hint: str, keyword: str = "", platform: str = "", rel_fn=None) -> tuple[bool, str | None, str]:
    """Menilai relevansi konten LII memakai engine multi-lapis relevance_filter.py."""
    c = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(c) < 8:
        return False, None, "TEKS_TERLALU_PENDEK"
    if rel_fn is None:
        rel_fn = _get_lii_relevance_fn()
    if rel_fn is not None:
        ok, reason_code, _, resolved = rel_fn(c, topic_hint, keyword=keyword, platform=platform)
        final_topic = resolved if (ok and resolved in CANONICAL_TOPICS) else topic_hint
        return bool(ok), (final_topic if ok else None), str(reason_code or ("RELEVAN" if ok else "OUT_OF_CONTEXT"))
    return True, topic_hint, "RELEVAN"


def ingest_scraped_csvs(platforms=None, scrape_dir: str = SCRAPE_DIR, db_path: str = DB_PATH) -> dict:
    """
    Reads scraped_<Platform>_Only.csv files, validates LII relevance (NU, Muhammadiyah, BAZNAS),
    inserts brand-new rows with is_labeled=0, and updates engagement on existing rows.
    """
    colab_dir = os.path.join(ROOT_DIR, "colab_cells")
    detect_topic_fn = None
    parse_wib_fn = None
    if os.path.isdir(colab_dir):
        import sys
        if colab_dir not in sys.path:
            sys.path.insert(0, colab_dir)
        try:
            from cell_02_config import detect_topic as _dt, parse_to_standard_wib as _pw
            detect_topic_fn = _dt
            parse_wib_fn = _pw
        except Exception:
            pass

    target_plats = platforms or list(PLATFORM_CSV_MAP.keys())
    rel_fn = _get_lii_relevance_fn()
    conn = get_connection(db_path)
    cur = conn.cursor()
    now_iso = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB")
    today_str = datetime.now(WIB).strftime("%Y-%m-%d")

    stats = {"inserted_new": 0, "updated_existing": 0, "rejected_irrelevant": 0, "by_platform": {}}

    for plat in target_plats:
        csv_name = PLATFORM_CSV_MAP.get(plat)
        if not csv_name:
            continue
        csv_path = os.path.join(scrape_dir, csv_name)
        if not os.path.exists(csv_path):
            continue

        try:
            try:
                df_csv = pd.read_csv(csv_path, encoding="utf-8-sig", low_memory=False)
            except Exception:
                df_csv = pd.read_csv(csv_path, low_memory=False)
        except Exception as e:
            print(f"[DB-INGEST] Skip {csv_name}: {e}")
            continue

        if df_csv.empty:
            continue

        plat_new = 0
        for row in df_csv.to_dict("records"):
            raw_c = str(row.get("content") or row.get("raw_content") or row.get("description") or "").strip()
            desc_c = str(row.get("description") or "").strip()
            if plat in ("News", "YouTube") and desc_c and desc_c.lower() not in ("nan", "none") and desc_c not in raw_c:
                full_text = f"{raw_c} | {desc_c}".strip(" |")
            else:
                full_text = raw_c
            clean_c = re.sub(r"\s+", " ", full_text).strip()
            if len(clean_c) < 8:
                continue

            kw_str = str(row.get("keyword") or "").strip()
            raw_t = str(row.get("topic") or "").strip()
            detected_t = None
            if detect_topic_fn is not None:
                try:
                    detected_t = detect_topic_fn(clean_c)
                except Exception:
                    detected_t = None

            topic_hint = normalize_lii_topic(detected_t or raw_t, kw_str, clean_c)
            if topic_hint not in CANONICAL_TOPICS:
                stats["rejected_irrelevant"] += 1
                continue

            is_rel, resolved_t, _ = evaluate_lii_relevance(
                clean_c, topic_hint=topic_hint, keyword=kw_str, platform=plat, rel_fn=rel_fn
            )
            if not is_rel or resolved_t not in CANONICAL_TOPICS:
                stats["rejected_irrelevant"] += 1
                continue
            topic_val = resolved_t

            url_str = str(row.get("url") or "").strip()
            auth = str(row.get("author") or row.get("source") or row.get("handle") or "anonim").strip()
            if not auth or auth.lower() in ("nan", "none"):
                auth = "anonim"
            handle = str(row.get("handle") or "").strip()
            if handle.lower() in ("nan", "none"):
                handle = ""
            pid = str(row.get("post_id") or "").strip()
            if pid.lower() in ("nan", "none"):
                pid = ""

            norm_u = normalize_url_key(url_str, clean_c, auth, plat, pid)

            c_raw = str(row.get("created_at") or row.get("date") or "").strip()
            wib_str, d_str = None, None
            if parse_wib_fn is not None and c_raw:
                wib_str, d_str, _ = parse_wib_fn(c_raw, platform_name=plat)
            has_explicit_date = bool(d_str)
            if not d_str:
                m_d = re.search(r"(\d{4}-\d{2}-\d{2})", c_raw)
                if m_d:
                    d_str = m_d.group(1)
                    has_explicit_date = True
                else:
                    d_str = today_str
            if not wib_str:
                wib_str = f"{d_str} 12:00:00 WIB"
            ym_str = d_str[:7]

            likes = _safe_int(row.get("likes", 0))
            comments = _safe_int(row.get("comments", 0))
            shares = _safe_int(row.get("shares", 0))
            reposts = _safe_int(row.get("reposts", row.get("retweets", 0)))
            views = _safe_int(row.get("views", 0))
            likes, comments, shares = sanitize_fb_engagement(plat, likes, comments, shares)
            tot_eng = likes + comments + shares + reposts
            reach = views + likes * 3 + comments * 5 + shares * 10 + reposts * 10
            h_str, m_str = _extract_entities_str(clean_c)
            loc_str = str(row.get("location") or "").strip()
            if loc_str.lower() in ("nan", "none"):
                loc_str = ""

            exists = cur.execute("SELECT is_labeled, date_str FROM posts WHERE norm_url = ?", (norm_u,)).fetchone()
            if exists is None:
                cur.execute(
                    """
                    INSERT INTO posts (
                        norm_url, post_id, platform, topic, keyword, user_id, author, handle, location, url,
                        raw_content, cleaned_content, hashtags, mentions, emojis, created_at,
                        likes, comments, shares, reposts, views, total_engagement,
                        date_str, year_month, reach, is_labeled, updated_at
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?)
                    """,
                    (
                        norm_u, pid, plat, topic_val, kw_str,
                        str(row.get("user_id") or pid or ""),
                        auth, handle, loc_str, url_str, clean_c, clean_c, h_str, m_str, "",
                        wib_str, likes, comments, shares, reposts, views, tot_eng,
                        d_str, ym_str, reach, now_iso,
                    ),
                )
                plat_new += 1
                stats["inserted_new"] += 1
            else:
                if has_explicit_date and exists[1] != d_str:
                    cur.execute(
                        """
                        UPDATE posts
                        SET created_at = ?,
                            date_str = ?,
                            year_month = ?,
                            likes = MAX(likes, ?),
                            comments = MAX(comments, ?),
                            shares = MAX(shares, ?),
                            reposts = MAX(reposts, ?),
                            views = MAX(views, ?),
                            total_engagement = MAX(total_engagement, ?),
                            reach = MAX(reach, ?),
                            location = CASE WHEN (location IS NULL OR location = '') AND ? != '' THEN ? ELSE location END,
                            updated_at = ?
                        WHERE norm_url = ?
                        """,
                        (wib_str, d_str, ym_str, likes, comments, shares, reposts, views, tot_eng, reach, loc_str, loc_str, now_iso, norm_u),
                    )
                else:
                    cur.execute(
                        """
                        UPDATE posts
                        SET likes = MAX(likes, ?),
                            comments = MAX(comments, ?),
                            shares = MAX(shares, ?),
                            reposts = MAX(reposts, ?),
                            views = MAX(views, ?),
                            total_engagement = MAX(total_engagement, ?),
                            reach = MAX(reach, ?),
                            location = CASE WHEN (location IS NULL OR location = '') AND ? != '' THEN ? ELSE location END,
                            updated_at = ?
                        WHERE norm_url = ?
                        """,
                        (likes, comments, shares, reposts, views, tot_eng, reach, loc_str, loc_str, now_iso, norm_u),
                    )
                stats["updated_existing"] += 1

        conn.commit()
        stats["by_platform"][plat] = plat_new

    conn.close()
    return stats


def fetch_unlabeled_posts(limit: int = 10000, db_path: str = DB_PATH) -> list:
    conn = get_connection(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT norm_url, platform, topic, author, location, raw_content, cleaned_content FROM posts WHERE is_labeled = 0 LIMIT ?",
        (limit,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def sanitize_fb_engagement(plat: str, likes: int, comments: int, shares: int) -> tuple[int, int, int]:
    """Memperbaiki artefak 500.000 & pengali 1.000x ('48 komentar' -> 48000, '1 menyukai' -> 500000) pada Facebook."""
    likes = max(0, min(int(likes or 0), 500_000))
    comments = max(0, min(int(comments or 0), 500_000))
    shares = max(0, min(int(shares or 0), 500_000))
    if likes < 1000 and comments >= 50_000:
        comments = 0
    if likes < 1000 and shares >= 50_000:
        shares = 0
    if str(plat or "").strip().lower() == "facebook":
        if comments >= 499_000:
            comments = 0
        if shares >= 499_000:
            shares = 0
        if likes >= 499_000 and comments < 500:
            likes = 0
        if comments >= 2000 and (comments % 1000 == 0) and likes < (comments // 5):
            comments //= 1000
        if shares >= 2000 and (shares % 1000 == 0) and likes < (shares // 5):
            shares //= 1000
        if likes >= 1000 and (likes % 1000 == 0) and (
            (comments + shares) <= 5 or likes >= (comments + shares + 1) * 1500
        ):
            likes //= 1000
    return likes, comments, shares


def sanitize_fb_engagement_df(df: pd.DataFrame) -> pd.DataFrame:
    """Sanitasi vektorial artefak engagement Facebook pada DataFrame sebelum ekspor / render UI."""
    if df is None or df.empty or "platform" not in df.columns:
        return df
    is_fb = df["platform"].astype(str).str.lower() == "facebook"
    if not is_fb.any():
        return df
    c_499 = is_fb & (df["comments"] >= 499_000)
    if c_499.any():
        df.loc[c_499, "comments"] = 0
    s_499 = is_fb & (df["shares"] >= 499_000)
    if s_499.any():
        df.loc[s_499, "shares"] = 0
    l_499 = is_fb & (df["likes"] >= 499_000) & (df["comments"] < 500)
    if l_499.any():
        df.loc[l_499, "likes"] = 0
    c_1k = is_fb & (df["comments"] >= 2000) & ((df["comments"] % 1000) == 0) & (df["likes"] < (df["comments"] // 5))
    if c_1k.any():
        df.loc[c_1k, "comments"] = (df.loc[c_1k, "comments"] // 1000).astype("int32")
    s_1k = is_fb & (df["shares"] >= 2000) & ((df["shares"] % 1000) == 0) & (df["likes"] < (df["shares"] // 5))
    if s_1k.any():
        df.loc[s_1k, "shares"] = (df.loc[s_1k, "shares"] // 1000).astype("int32")
    cs_sum = df["comments"] + df["shares"]
    l_1k = is_fb & (df["likes"] >= 1000) & ((df["likes"] % 1000) == 0) & (
        (cs_sum <= 5) | (df["likes"] >= (cs_sum + 1) * 1500)
    )
    if l_1k.any():
        df.loc[l_1k, "likes"] = (df.loc[l_1k, "likes"] // 1000).astype("int32")
    return df


def save_predictions(labeled_rows: list, db_path: str = DB_PATH) -> int:
    if not labeled_rows:
        return 0
    conn = get_connection(db_path)
    now_iso = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB")
    payload = [
        (
            r.get("translated_content") or None,
            r.get("translated_content") or None,
            r["raw_indobert_sentiment"],
            r["predicted_sentiment"],
            r["sentiment_name"],
            int(r["sentiment_label"]),
            float(r["sentiment_score"]),
            r["emotion"],
            r["emotion_9"],
            float(r["emotion_confidence"]),
            r["emotion_sentiment"],
            r["detected_region"],
            r["issue_category"],
            now_iso,
            r["norm_url"],
        )
        for r in labeled_rows
    ]
    conn.executemany(
        """
        UPDATE posts
        SET raw_content = COALESCE(?, raw_content),
            cleaned_content = COALESCE(?, cleaned_content),
            raw_indobert_sentiment = ?,
            predicted_sentiment = ?,
            sentiment_name = ?,
            sentiment_label = ?,
            sentiment_score = ?,
            emotion = ?,
            emotion_9 = ?,
            emotion_confidence = ?,
            emotion_sentiment = ?,
            detected_region = ?,
            issue_category = ?,
            is_labeled = 1,
            updated_at = ?
        WHERE norm_url = ?
        """,
        payload,
    )
    conn.commit()
    conn.close()
    return len(payload)


def append_active_learning_sample(sample: dict, csv_path: str = ACTIVE_LEARNING_CSV) -> bool:
    """
    Saves Gemini-arbitrated uncertain / hard samples into `gold_standard_active_learning.csv`
    (deduplicated by normalized text hash) for Sunday weekly IndoBERT re-training.
    """
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    text_clean = re.sub(r"\s+", " ", str(sample.get("cleaned_content", "")).strip())
    if len(text_clean) < 12:
        return False
    text_hash = hashlib.sha1(text_clean.lower().encode("utf-8", errors="ignore")).hexdigest()[:16]

    existing_hashes = set()
    if os.path.exists(csv_path):
        try:
            with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    existing_hashes.add(row.get("text_hash", ""))
        except Exception:
            pass

    if text_hash in existing_hashes:
        return False

    fieldnames = [
        "text_hash", "platform", "topic", "cleaned_content",
        "gemini_sentiment", "gemini_emotion", "indobert_raw_sentiment",
        "indobert_confidence", "reason", "created_at_wib",
    ]
    write_header = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    with open(csv_path, "a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({
            "text_hash": text_hash,
            "platform": sample.get("platform", ""),
            "topic": sample.get("topic", "Nahdlatul_Ulama"),
            "cleaned_content": text_clean,
            "gemini_sentiment": sample.get("gemini_sentiment", "Netral"),
            "gemini_emotion": sample.get("gemini_emotion", "Neutral"),
            "indobert_raw_sentiment": sample.get("indobert_raw_sentiment", ""),
            "indobert_confidence": round(float(sample.get("indobert_confidence", 0.0)), 4),
            "reason": sample.get("reason", ""),
            "created_at_wib": datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB"),
        })
    return True


def export_active_parquet(
    parquet_path: str = PARQUET_PATH,
    db_path: str = DB_PATH,
    rolling_days: int = 0,
    max_rows: int = 250_000,
) -> pd.DataFrame:
    """
    Exports labeled rows from SQLite into ZSTD-compressed `data/enriched_corpus_for_sna.parquet`
    (~34 MB for 138k rows, well within GitHub's 100 MB limit & Streamlit Cloud's 1 GB RAM).
    """
    conn = get_connection(db_path)
    query = "SELECT * FROM posts WHERE is_labeled = 1"
    params = []
    if rolling_days and rolling_days > 0:
        cutoff = (datetime.now(WIB) - timedelta(days=rolling_days)).strftime("%Y-%m-%d")
        query += " AND date_str >= ?"
        params.append(cutoff)
    query += " ORDER BY date_str DESC, total_engagement DESC"
    if max_rows and max_rows > 0:
        query += f" LIMIT {int(max_rows)}"

    df = pd.read_sql_query(query, conn, params=params)
    conn.close()

    if df.empty:
        return df

    # Guardrail otomatis di setiap ekspor Parquet (termasuk fast30 tiap 30 menit):
    # 1) Saring seluruh 7 platform dari data non-LII & rekonsiliasi topik
    try:
        from tools.relevance_filter import filter_lii_dataframe
        df = filter_lii_dataframe(df)
        if df.empty:
            return df
    except Exception:
        pass

    # 2) Sanitasi artefak parsing ID post & pengali 1.000x Facebook
    for col in ("likes", "comments", "shares", "reposts", "views"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0, upper=500_000).astype("int32")
    bad_comm = (df["likes"] < 1000) & (df["comments"] >= 50_000)
    bad_sh = (df["likes"] < 1000) & (df["shares"] >= 50_000)
    if bad_comm.any():
        df.loc[bad_comm, "comments"] = 0
    if bad_sh.any():
        df.loc[bad_sh, "shares"] = 0
    df = sanitize_fb_engagement_df(df)
    df["total_engagement"] = (df["likes"] + df["comments"] + df["shares"] + df["reposts"]).astype("int32")
    df["reach"] = (df["views"] + df["likes"] * 3 + df["comments"] * 5 + df["shares"] * 10 + df["reposts"] * 10).astype("int32")

    # 3) Guardrail sentimen cepat & penyelarasan valensi 3-arah Sentimen x Emosi
    try:
        from src.data_loader import _apply_fast_lii_sentiment_guardrail
        _apply_fast_lii_sentiment_guardrail(df)
    except Exception:
        pass
    try:
        if "emotion" in df.columns and "sentiment_name" in df.columns:
            neg_mis = (df["sentiment_name"] == "Negatif") & (~df["emotion"].isin(["Anger", "Disgust", "Fear", "Sadness"]))
            pos_mis = (df["sentiment_name"] == "Positif") & (~df["emotion"].isin(["Trust", "Joy", "Anticipation"]))
            net_mis = (df["sentiment_name"] == "Netral") & (~df["emotion"].isin(["Neutral", "Anticipation", "Surprise"]))
            mis = neg_mis | pos_mis | net_mis
            if mis.any():
                from src.sentiment_corrector import align_emotion_valence_9class
                df.loc[mis, "emotion"] = [
                    align_emotion_valence_9class(t, s, e)
                    for t, s, e in zip(df.loc[mis, "cleaned_content"], df.loc[mis, "sentiment_name"], df.loc[mis, "emotion"])
                ]
                if "emotion_9" in df.columns:
                    df.loc[mis, "emotion_9"] = df.loc[mis, "emotion"]
    except Exception:
        pass

    df["date"] = pd.to_datetime(df["date_str"], errors="coerce")
    for col in PARQUET_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[PARQUET_COLUMNS]

    tmp_parquet = parquet_path + ".tmp"
    df.to_parquet(tmp_parquet, index=False, compression="zstd", compression_level=9)
    os.replace(tmp_parquet, parquet_path)
    return df


def prune_irrelevant_posts(
    db_path: str = DB_PATH,
    parquet_path: str = PARQUET_PATH,
    dry_run: bool = True,
) -> dict:
    """Mengaudit dan (jika dry_run=False) memindahkan baris tidak relevan LII ke karantina lalu menghapus dari DB."""
    rel_fn = _get_lii_relevance_fn()
    conn = get_connection(db_path)
    df = pd.read_sql_query("SELECT * FROM posts", conn)
    if df.empty:
        conn.close()
        return {"total": 0, "kept": 0, "removed": 0, "reconciled": 0, "by_reason": {}, "by_platform": {}, "quarantine_path": None, "samples": []}

    bad_urls = []
    reconcile_updates = []
    reason_counts = {}
    plat_counts = {}
    samples = []

    for row in df.to_dict("records"):
        txt = str(row.get("raw_content") or row.get("cleaned_content") or "").strip()
        tp = normalize_lii_topic(row.get("topic", ""), row.get("keyword", ""), txt) or "Nahdlatul_Ulama"
        kw = str(row.get("keyword") or "")
        pl = str(row.get("platform") or "Unknown")
        ok, resolved_t, reason = evaluate_lii_relevance(txt, topic_hint=tp, keyword=kw, platform=pl, rel_fn=rel_fn)
        if not ok:
            bad_urls.append(row["norm_url"])
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            plat_counts[pl] = plat_counts.get(pl, 0) + 1
            if len(samples) < 10:
                samples.append((pl, str(row.get("date_str") or ""), f"{tp}:{reason}", txt[:130]))
        elif resolved_t and resolved_t != row.get("topic"):
            reconcile_updates.append((resolved_t, row["norm_url"]))

    q_path = None
    if not dry_run:
        cur = conn.cursor()
        if reconcile_updates:
            cur.executemany("UPDATE posts SET topic = ? WHERE norm_url = ?", reconcile_updates)
        if bad_urls:
            bad_set = set(bad_urls)
            df_bad = df[df["norm_url"].isin(bad_set)].copy()
            ts = datetime.now(WIB).strftime("%Y%m%d_%H%M%S")
            q_path = os.path.join(DATA_DIR, f"quarantined_irrelevant_{ts}.parquet")
            df_bad.to_parquet(q_path, index=False, compression="zstd", compression_level=9)
            for i in range(0, len(bad_urls), 500):
                chunk = bad_urls[i:i + 500]
                ph = ",".join("?" for _ in chunk)
                cur.execute(f"DELETE FROM posts WHERE norm_url IN ({ph})", chunk)
        conn.commit()
        conn.close()
        if bad_urls or reconcile_updates:
            export_active_parquet(parquet_path=parquet_path, db_path=db_path)
    else:
        conn.close()

    return {
        "total": len(df),
        "kept": len(df) - len(bad_urls),
        "removed": len(bad_urls),
        "reconciled": len(reconcile_updates),
        "by_reason": reason_counts,
        "by_platform": plat_counts,
        "quarantine_path": q_path,
        "samples": samples,
    }
