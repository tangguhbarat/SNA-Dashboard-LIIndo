"""
Targeted Date & Date-Range Scraper + Gap Inspector
==================================================
Mendukung scraping berdasarkan:
  1. Tanggal khusus tunggal   : --date 2026-11-29
  2. Beberapa tanggal terpisah: --dates 2026-11-28,2026-11-29,2026-12-01
  3. Rentang tanggal          : --since 2026-11-27 --until 2026-12-01
  4. Otomatis isi tanggal nol : --fill-gaps (deteksi tanggal kosong di DB/Parquet lalu scrape)
  5. Cek tanggal kosong saja  : --check-gaps [--since YYYY-MM-DD] [--until YYYY-MM-DD]

Mendukung Windows lokal maupun Ubuntu Server (memakai room isolation & pipeline lock).
"""

import os
import sys
import glob
import json
import time
import shutil
import signal
import sqlite3
import argparse
import threading
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone

_ACTIVE_PROCS: set = set()
_PROCS_LOCK = threading.Lock()
_STOP_EVENT = threading.Event()

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import pandas as pd

WIB = timezone(timedelta(hours=7))
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
COLAB_DIR = os.path.join(ROOT_DIR, "colab_cells")
DATA_DIR = os.path.join(ROOT_DIR, "data")
SCRAPE_DIR = os.path.join(ROOT_DIR, "ScrapeData")

if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

IS_LII = (
    os.path.exists(os.path.join(DATA_DIR, "lii_master.db"))
    or "LII" in os.path.basename(ROOT_DIR).upper()
)
PROJECT_LABEL = "LII" if IS_LII else "KEMENPU"
DEFAULT_GAP_START = "2026-01-01" if IS_LII else "2025-11-01"

PLATFORMS = {
    "news": ("News", "scraped_News_Only.csv", "run_news_only.py", "fast"),
    "twitter": ("Twitter", "scraped_Twitter_Only.csv", "run_twitter_only.py", "fast"),
    "facebook": ("Facebook", "scraped_Facebook_Only.csv", "run_facebook_only.py", "fast"),
    "youtube": ("YouTube", "scraped_YouTube_Only.csv", "run_youtube_only.py", "slow"),
    "instagram": ("Instagram", "scraped_Instagram_Only.csv", "run_instagram_only.py", "slow"),
    "threads": ("Threads", "scraped_Threads_Only.csv", "run_threads_only.py", "slow"),
    "tiktok": ("TikTok", "scraped_TikTok_Only.csv", "run_tiktok_only.py", "slow"),
}

PLATFORM_GROUPS = {
    "all": ["news", "twitter", "facebook", "youtube", "instagram", "threads", "tiktok"],
    "fast": ["news", "twitter", "facebook"],
    "slow": ["youtube", "instagram", "threads", "tiktok"],
    "noapi": ["instagram", "twitter", "facebook", "threads", "tiktok"],
}


def _load_dotenv_safe():
    """Memuat variabel .env tanpa menimpa env shell yang sudah diset eksplisit."""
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


def _parse_iso_date(val: str) -> date:
    return date.fromisoformat(str(val).strip()[:10])


def resolve_platform_keys(spec: str) -> list[str]:
    """Memetakan 'all', 'fast', 'slow', atau daftar platform koma menjadi list terurut."""
    out = []
    aliases = {
        "x": "twitter", "ig": "instagram", "fb": "facebook", "yt": "youtube", "tt": "tiktok",
        "sosmed": "noapi", "browser": "noapi", "tanpa_api": "noapi", "no-api": "noapi",
    }
    for raw in str(spec or "all").split(","):
        tok = aliases.get(raw.strip().lower(), raw.strip().lower())
        if not tok:
            continue
        if tok in PLATFORM_GROUPS:
            for k in PLATFORM_GROUPS[tok]:
                if k not in out:
                    out.append(k)
        elif tok in PLATFORMS:
            if tok not in out:
                out.append(tok)
        else:
            raise ValueError(f"Platform tidak dikenal: '{raw.strip()}'. Pilihan: all, fast, slow, {', '.join(PLATFORMS)}")
    return out


def _group_contiguous_dates(dates: list[date]) -> list[tuple[date, date]]:
    """Menggabungkan tanggal berurutan menjadi rentang (start, end) agar scraping efisien."""
    if not dates:
        return []
    uniq = sorted(set(dates))
    ranges = []
    s = e = uniq[0]
    for d in uniq[1:]:
        if d == e + timedelta(days=1):
            e = d
        else:
            ranges.append((s, e))
            s = e = d
    ranges.append((s, e))
    return ranges


def _load_database_frame() -> tuple[pd.DataFrame, str]:
    """Membaca sumber data paling lengkap antara SQLite warehouse (jika non-kosong) dan Parquet."""
    db_candidates = [
        os.path.join(DATA_DIR, "lii_master.db" if IS_LII else "kemenpu_master.db"),
        os.path.join(DATA_DIR, "pu_master.db"),
        os.path.join(DATA_DIR, "master_corpus.db"),
    ]
    pq_path = os.path.join(DATA_DIR, "enriched_corpus_for_sna.parquet")

    frames = []
    for db_p in db_candidates:
        if os.path.exists(db_p) and os.path.getsize(db_p) > 0:
            try:
                con = sqlite3.connect(db_p)
                cols = [r[1] for r in con.execute("PRAGMA table_info(posts)").fetchall()]
                if cols:
                    d_col = "date_str" if "date_str" in cols else ("date" if "date" in cols else "created_at")
                    sel = f"{d_col} AS _dt, platform" if "platform" in cols else f"{d_col} AS _dt, '' AS platform"
                    df_db = pd.read_sql_query(f"SELECT {sel} FROM posts", con)
                    con.close()
                    if len(df_db) > 0:
                        frames.append((f"SQLite ({os.path.basename(db_p)})", df_db))
                        break
                con.close()
            except Exception:
                pass

    if os.path.exists(pq_path):
        try:
            try:
                import pyarrow.parquet as pq
                pq_cols = pq.ParquetFile(pq_path).schema_arrow.names
            except Exception:
                pq_cols = None
            d_col = (
                next((c for c in ("date_str", "created_at_parsed", "date", "created_at") if c in pq_cols), None)
                if pq_cols is not None else "date"
            )
            read_cols = [c for c in (d_col, "platform") if c and (pq_cols is None or c in pq_cols)]
            df_pq_head = pd.read_parquet(pq_path, columns=read_cols or None)
            if d_col is None:
                d_col = next((c for c in ("date_str", "created_at_parsed", "date", "created_at") if c in df_pq_head.columns), None)
            if d_col and d_col in df_pq_head.columns:
                df_pq = pd.DataFrame({
                    "_dt": df_pq_head[d_col],
                    "platform": df_pq_head["platform"] if "platform" in df_pq_head.columns else "",
                })
                frames.append(("Parquet (enriched_corpus_for_sna.parquet)", df_pq))
        except Exception:
            pass

    if not frames:
        return pd.DataFrame(columns=["_dt", "platform"]), "none"

    frames.sort(key=lambda x: len(x[1]), reverse=True)
    best_src, best_df = frames[0]
    return best_df, best_src


def inspect_date_gaps(check_since: str | None = None, check_until: str | None = None, low_threshold: int = 30) -> dict:
    """Menganalisis tanggal kosong (0 data) dan tanggal volume minim per platform."""
    df_db, source_name = _load_database_frame()
    today_wib = datetime.now(WIB).date()
    s_bound = _parse_iso_date(check_since or DEFAULT_GAP_START)
    u_bound = _parse_iso_date(check_until) if check_until else today_wib
    if u_bound < s_bound:
        s_bound, u_bound = u_bound, s_bound

    if df_db.empty:
        all_days = [s_bound + timedelta(days=i) for i in range((u_bound - s_bound).days + 1)]
        return {
            "source": source_name,
            "total_rows": 0,
            "since": s_bound,
            "until": u_bound,
            "empty_dates": all_days,
            "low_dates": [],
            "daily_counts": {},
            "recent_matrix": pd.DataFrame(),
        }

    dt_series = pd.to_datetime(df_db["_dt"].astype(str).str.replace(" WIB", "", regex=False), errors="coerce")
    valid_mask = dt_series.notna()
    d_only = dt_series[valid_mask].dt.date
    counts = d_only.value_counts().sort_index()

    sub_days = [s_bound + timedelta(days=i) for i in range((u_bound - s_bound).days + 1)]
    empty_dates = [d for d in sub_days if counts.get(d, 0) == 0]
    low_dates = [(d, int(counts.get(d, 0))) for d in sub_days if 0 < counts.get(d, 0) < low_threshold]

    recent_start = max(s_bound, u_bound - timedelta(days=13))
    recent_mask = valid_mask & (dt_series.dt.date >= recent_start) & (dt_series.dt.date <= u_bound)
    recent_matrix = pd.DataFrame()
    if recent_mask.any() and "platform" in df_db.columns:
        recent_matrix = pd.crosstab(dt_series[recent_mask].dt.date, df_db.loc[recent_mask, "platform"])

    return {
        "source": source_name,
        "total_rows": int(len(df_db)),
        "min_data_date": d_only.min() if len(d_only) else None,
        "max_data_date": d_only.max() if len(d_only) else None,
        "since": s_bound,
        "until": u_bound,
        "empty_dates": empty_dates,
        "low_dates": low_dates,
        "daily_counts": {k: int(v) for k, v in counts.items() if s_bound <= k <= u_bound},
        "recent_matrix": recent_matrix,
    }


def print_gap_report(info: dict):
    """Mencetak ringkasan tanggal kosong & tanggal parsial secara rapi ke terminal."""
    print("=" * 72)
    print(f"CEK KEKOSONGAN TANGGAL DATABASE — {PROJECT_LABEL}")
    print("=" * 72)
    print(f"Sumber Data   : {info['source']} ({info['total_rows']:,} baris)")
    if info.get("min_data_date"):
        print(f"Cakupan DB    : {info['min_data_date']} s.d. {info['max_data_date']}")
    print(f"Rentang Audit : {info['since']} s.d. {info['until']}")

    empties = info["empty_dates"]
    print(f"\nTanggal KOSONG TOTAL (0 data) : {len(empties)} hari")
    if empties:
        grouped = _group_contiguous_dates(empties)
        span_strs = [f"{a}" if a == b else f"{a} s.d. {b}" for a, b in grouped]
        print("  Rentang kosong : " + ", ".join(span_strs))
        print("  Daftar lengkap : " + ", ".join(str(d) for d in empties))
    else:
        print("  Tidak ada tanggal kosong pada rentang audit.")

    lows = info["low_dates"]
    print(f"\nTanggal MINIM (<30 baris)     : {len(lows)} hari")
    if lows:
        print("  " + ", ".join(f"{d} ({c} baris)" for d, c in lows))

    mat = info.get("recent_matrix")
    if isinstance(mat, pd.DataFrame) and not mat.empty:
        print("\nDistribusi Harian x Platform (14 hari terakhir):")
        print(mat.to_string())

    past_empties = [d for d in empties if d < datetime.now(WIB).date()]
    if past_empties:
        grouped_past = _group_contiguous_dates(past_empties)
        s0, e0 = grouped_past[-1]
        print("\nRun Key Rekomendasi untuk Mengisi Kekosongan Terbaru:")
        print(f"  python run_date_scraper.py --since {s0} --until {e0} --platforms all --pipeline")
    print("=" * 72)


def _count_csv_in_windows(csv_file: str, windows: list[tuple[date, date]]) -> tuple[int, dict]:
    """Menghitung total baris CSV dan jumlah baris per window target."""
    csv_path = os.path.join(SCRAPE_DIR, csv_file)
    if not os.path.exists(csv_path):
        return 0, {f"{a}..{b}": 0 for a, b in windows}
    try:
        df = pd.read_csv(csv_path, usecols=lambda c: c in ("created_at", "date"), low_memory=False)
        total = len(df)
        d_col = "date" if "date" in df.columns else ("created_at" if "created_at" in df.columns else None)
        if not d_col or total == 0:
            return total, {f"{a}..{b}": 0 for a, b in windows}
        dt = pd.to_datetime(df[d_col].astype(str).str.replace(" WIB", "", regex=False), errors="coerce").dt.date
        win_cnts = {}
        for a, b in windows:
            win_cnts[f"{a}..{b}"] = int(((dt >= a) & (dt <= b)).sum())
        return total, win_cnts
    except Exception:
        return 0, {f"{a}..{b}": 0 for a, b in windows}


def _clear_overlapping_window_markers(since_d: date, until_d: date, platform_keys: list[str]):
    """Menghapus penanda window selesai yang tumpang-tindih dengan target agar backfill tidak di-skip."""
    patterns = []
    if "twitter" in platform_keys:
        patterns.append(".twitter_windows_done*.json")
    if "youtube" in platform_keys:
        patterns.append(".youtube_windows_done*.json")
    s_iso, u_iso = since_d.isoformat(), until_d.isoformat()

    def _overlaps(key: str) -> bool:
        s_key = str(key)
        if s_key.endswith("|FULL"):
            return True
        parts = s_key.split("|")
        if len(parts) >= 3:
            w_s = parts[-2][:10]
            w_e = parts[-1][:10]
            if len(w_s) == 10 and len(w_e) == 10 and not (w_e < s_iso or w_s > u_iso):
                return True
        return False

    for pat in patterns:
        for fp in glob.glob(os.path.join(SCRAPE_DIR, pat)):
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    items = json.load(f)
                if isinstance(items, dict):
                    done_list = list(items.get("done", []))
                    empty_list = list(items.get("empty", []))
                    kept_done = [k for k in done_list if not _overlaps(k)]
                    removed = (len(done_list) - len(kept_done)) + len(empty_list)
                    if removed > 0:
                        items["done"] = kept_done
                        items["empty"] = []
                        with open(fp, "w", encoding="utf-8") as f:
                            json.dump(items, f)
                        print(f"[WINDOW RESET] {os.path.basename(fp)}: menghapus {removed} marker/empty tumpang-tindih ({s_iso}..{u_iso}).")
                elif isinstance(items, list):
                    kept = [k for k in items if not _overlaps(k)]
                    removed = len(items) - len(kept)
                    if removed > 0:
                        with open(fp, "w", encoding="utf-8") as f:
                            json.dump(kept, f)
                        print(f"[WINDOW RESET] {os.path.basename(fp)}: menghapus {removed} marker tumpang-tindih ({s_iso}..{u_iso}).")
            except Exception:
                pass


def _reset_ig_phase1_flags():
    """Memastikan Instagram Fase 1 mencari URL baru untuk rentang tanggal kustom."""
    q_path = os.path.join(SCRAPE_DIR, ".ig_pending_urls.json")
    if not os.path.exists(q_path):
        return
    try:
        with open(q_path, "r", encoding="utf-8") as f:
            q_data = json.load(f)
        changed = False
        if isinstance(q_data, dict):
            for kw, entry in q_data.items():
                if isinstance(entry, dict) and entry.get("phase1_done"):
                    entry["phase1_done"] = False
                    changed = True
        if changed:
            with open(q_path, "w", encoding="utf-8") as f:
                json.dump(q_data, f, ensure_ascii=False, indent=2)
            print("[IG RESET] Flag phase1_done direset agar pencarian URL rentang kustom aktif.")
    except Exception:
        pass


def _build_runner_args(plat_key: str, span_days: int, args) -> list[str]:
    """Menyusun argumen CLI yang kompatibel untuk runner PU maupun LII."""
    cli_args = []
    if IS_LII:
        cli_args.append("--ta")
    if args.topic:
        cli_args.append(f"--topic={args.topic}")
    if getattr(args, "no_abbrev", False):
        kw_val = (
            "Nahdlatul Ulama,Muhammadiyah,Badan Amil Zakat Nasional"
            if IS_LII else
            "Kementerian Pekerjaan Umum,Menteri Pekerjaan Umum"
        )
        cli_args.append(f"--keyword={kw_val}")
    elif getattr(args, "keyword", None):
        cli_args.append(f"--keyword={args.keyword}")
    elif getattr(args, "primary", False):
        cli_args.append("--primary")
    elif args.all_keywords and plat_key in ("instagram", "threads", "twitter", "facebook", "news", "youtube", "tiktok"):
        cli_args.append("--all-keywords")
    if args.target and plat_key in ("instagram", "threads"):
        cli_args.append(f"--limit={args.target}")

    if plat_key == "twitter":
        if span_days <= 5 and not args.force_slice:
            cli_args.append("--no-slice")
        elif span_days <= 35:
            cli_args.append("--slice=week")
    elif plat_key == "instagram" and not IS_LII:
        cli_args.append("--rescan")
        if os.name == "nt":
            cli_args.append("--google")
    return cli_args


def _terminate_proc(proc, grace_sec: float = 4.0):
    """Menghentikan proses beserta process group-nya dengan aman (SIGINT -> SIGTERM -> SIGKILL)."""
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name != "nt":
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGINT)
            try:
                proc.wait(timeout=grace_sec)
                return
            except subprocess.TimeoutExpired:
                os.killpg(pgid, signal.SIGTERM)
                time.sleep(1.5)
                if proc.poll() is None:
                    os.killpg(pgid, signal.SIGKILL)
        else:
            proc.terminate()
    except Exception:
        pass


def _terminate_all_active_procs():
    """Menghentikan seluruh subprocess scraper aktif saat user menekan Ctrl+C."""
    _STOP_EVENT.set()
    with _PROCS_LOCK:
        procs = list(_ACTIVE_PROCS)
    for p in procs:
        _terminate_proc(p)


def _run_one_platform(plat_key: str, since_d: date, until_d: date, args) -> bool:
    """Menjalankan satu skrip scraper platform untuk rentang [since_d, until_d]."""
    if _STOP_EVENT.is_set():
        return False
    plat_name, csv_file, script_name, _ = PLATFORMS[plat_key]
    script_path = os.path.join(COLAB_DIR, script_name)
    if not os.path.exists(script_path):
        print(f"[SKIP] {plat_name}: {script_path} tidak ditemukan.")
        return False

    span_days = (until_d - since_d).days + 1
    cli_args = _build_runner_args(plat_key, span_days, args)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["SCRAPE_SINCE"] = since_d.isoformat()
    env["SCRAPE_UNTIL"] = until_d.isoformat()
    env["SCRAPE_TARGETED"] = "1"
    env.setdefault("ACCOUNT_LOCK_WAIT_SEC", str(max(int(args.timeout or 10800), 10800)))
    if IS_LII:
        env["PROJECT_MODE"] = "LII"
    if args.target:
        env["TARGET_RESULTS"] = str(args.target)
        env["IG_MAX_PRIMARY"] = str(args.target)
        env["IG_MAX_PER_TOPIC"] = str(args.target)
        env["THREADS_MAX_PRIMARY"] = str(args.target)
        env["THREADS_MAX_PER_TOPIC"] = str(args.target)
    elif os.name != "nt":
        # Kuota seimbang di server agar seluruh topik & keyword kebagian jatah merata dalam timeout
        env.setdefault("TARGET_RESULTS", "300")
        env.setdefault("IG_MAX_PRIMARY", "350")
        env.setdefault("IG_MAX_SECONDARY", "120")
        env.setdefault("IG_MAX_PER_TOPIC", "350")
        env.setdefault("THREADS_MAX_PRIMARY", "350")
        env.setdefault("THREADS_MAX_SECONDARY", "120")
        env.setdefault("THREADS_MAX_PER_TOPIC", "350")
    if args.headless is True or (args.headless is None and os.name != "nt"):
        env["HEADLESS"] = "1"
    elif args.headless is False:
        env.pop("HEADLESS", None)

    cmd = [sys.executable, "-u", script_path] + cli_args
    xvfb_tag = ""
    if (
        os.name != "nt"
        and plat_key in ("twitter", "facebook", "instagram", "threads", "tiktok")
        and not env.get("DISPLAY")
    ):
        xvfb_bin = shutil.which("xvfb-run")
        if xvfb_bin:
            cmd = [xvfb_bin, "-a", "--server-args=-screen 0 1920x1080x24"] + cmd
            xvfb_tag = " [xvfb-run]"
    print(f"\n[START {plat_name.upper()}{xvfb_tag}] {since_d} s.d. {until_d} | cmd: {' '.join([script_name] + cli_args)}", flush=True)
    t0 = time.time()
    proc = None
    try:
        popen_kw = dict(cwd=COLAB_DIR, env=env)
        if os.name != "nt":
            popen_kw["start_new_session"] = True
        proc = subprocess.Popen(cmd, **popen_kw)
        with _PROCS_LOCK:
            _ACTIVE_PROCS.add(proc)
        rc = proc.wait(timeout=args.timeout)
        print(f"[END {plat_name.upper()}] exit={rc} ({time.time() - t0:.1f}s)", flush=True)
        return rc == 0
    except subprocess.TimeoutExpired:
        print(f"[TIMEOUT {plat_name.upper()}] melewati {args.timeout}s -> proses dihentikan aman.", flush=True)
        _terminate_proc(proc)
        return False
    except KeyboardInterrupt:
        print(f"\n[INTERRUPTED {plat_name.upper()}] Dihentikan user.")
        _terminate_proc(proc)
        raise
    finally:
        if proc is not None:
            with _PROCS_LOCK:
                _ACTIVE_PROCS.discard(proc)


def _acquire_global_backfill_lock():
    """Menjamin backfill PU & LII di server Ubuntu berjalan bergantian (1 per 1) agar 1 akun sosmed tidak bentrok."""
    if os.name == "nt":
        return None
    import fcntl
    parent_dir = os.path.abspath(os.path.join(ROOT_DIR, ".."))
    locks_dir = os.environ.get("SNA_ROOM_LOCK_DIR") or os.path.join(parent_dir, "rooms", "_locks")
    os.makedirs(locks_dir, exist_ok=True)
    lock_path = os.path.join(locks_dir, "date_backfill_global.lock")
    fh = open(lock_path, "a+")
    waited = 0
    while True:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fh.seek(0)
            fh.truncate()
            fh.write(f"project={PROJECT_LABEL} pid={os.getpid()} started={datetime.now(WIB).isoformat()}\n")
            fh.flush()
            return fh
        except (OSError, IOError):
            if waited % 60 == 0:
                print(f"[BACKFILL QUEUE] Menunggu backfill project lain selesai dulu agar akun sosmed tidak tabrakan... ({datetime.now(WIB).strftime('%H:%M:%S')} WIB)", flush=True)
            time.sleep(10.0)
            waited += 10


def run_backfill(
    windows: list[tuple[date, date]],
    platform_keys: list[str],
    args,
) -> dict:
    """Menjalankan scraping backfill di semua window dan opsional memicu pipeline server."""
    if os.name != "nt":
        try:
            from server_pipeline.orchestrator import _configure_room_environment
            _configure_room_environment()
        except Exception:
            pass
    _global_bf_lock_fh = _acquire_global_backfill_lock()

    before_stats = {
        k: _count_csv_in_windows(PLATFORMS[k][1], windows)
        for k in platform_keys
    }

    print("\n" + "=" * 72)
    print(f"DATE-TARGETED SCRAPER — {PROJECT_LABEL}")
    print("=" * 72)
    print("Window Target :", ", ".join(f"{a}" if a == b else f"{a}..{b}" for a, b in windows))
    print("Platform      :", ", ".join(PLATFORMS[k][0] for k in platform_keys))
    if getattr(args, "no_abbrev", False):
        kw_mode = "KEYWORD UTAMA NON-SINGKATAN (Nahdlatul Ulama, Muhammadiyah, Badan Amil Zakat Nasional)" if IS_LII else "KEYWORD UTAMA NON-SINGKATAN (Kementerian Pekerjaan Umum, Menteri Pekerjaan Umum)"
    elif getattr(args, "keyword", None):
        kw_mode = f"CUSTOM KEYWORD ({args.keyword})"
    elif getattr(args, "primary", False):
        kw_mode = "KEYWORD UTAMA PER TOPIK (--primary)"
    elif args.all_keywords:
        kw_mode = "SEMUA KEYWORD (--all-keywords)"
    else:
        kw_mode = "DEFAULT PER PLATFORM"
    print("Keyword Mode  :", kw_mode)
    print("Mode Eksekusi :", "PARALEL per grup" if args.parallel else "SEKUENSIAL")
    print("Pipeline DB   :", "AKTIF (Ingest + Label + Export + Publish)" if args.pipeline else "CSV ScrapeData Saja")
    print("=" * 72)

    results = {}
    for w_s, w_e in windows:
        _clear_overlapping_window_markers(w_s, w_e, platform_keys)
        if "instagram" in platform_keys:
            _reset_ig_phase1_flags()

        if args.parallel:
            fast_keys = [k for k in platform_keys if PLATFORMS[k][3] == "fast"]
            slow_keys = [k for k in platform_keys if PLATFORMS[k][3] == "slow"]
            for grp_name, grp_keys in [("GRUP FAST (News/X/FB)", fast_keys), ("GRUP BROWSER (YT/IG/Threads/TT)", slow_keys)]:
                if not grp_keys:
                    continue
                print(f"\n--- Menjalankan {grp_name}: {', '.join(grp_keys)} ---")
                pool = ThreadPoolExecutor(max_workers=len(grp_keys))
                try:
                    fut_map = {}
                    for idx, pk in enumerate(grp_keys):
                        if _STOP_EVENT.is_set():
                            break
                        if idx > 0:
                            time.sleep(5.0)
                        fut_map[pool.submit(_run_one_platform, pk, w_s, w_e, args)] = pk
                    for fut in as_completed(fut_map):
                        pk = fut_map[fut]
                        try:
                            results[(str(w_s), str(w_e), pk)] = bool(fut.result())
                        except Exception as exc:
                            print(f"[ERROR {pk}] {exc}")
                            results[(str(w_s), str(w_e), pk)] = False
                    pool.shutdown(wait=True)
                except KeyboardInterrupt:
                    print("\n[CTRL+C] Menghentikan seluruh proses scraper aktif...")
                    _terminate_all_active_procs()
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
        else:
            for pk in platform_keys:
                results[(str(w_s), str(w_e), pk)] = _run_one_platform(pk, w_s, w_e, args)

    print("\n" + "=" * 72)
    print("RINGKASAN HASIL SCRAPING PER PLATFORM")
    print("=" * 72)
    for k in platform_keys:
        p_name, csv_f, _, _ = PLATFORMS[k]
        b_tot, b_win = before_stats[k]
        a_tot, a_win = _count_csv_in_windows(csv_f, windows)
        b_sum = sum(b_win.values())
        a_sum = sum(a_win.values())
        print(f"- {p_name:<10} | Total CSV: {b_tot:,} -> {a_tot:,} (+{max(0, a_tot - b_tot):,}) | Di target: {b_sum:,} -> {a_sum:,} (+{max(0, a_sum - b_sum):,})")

    if args.pipeline:
        print("\n[PIPELINE] Menjalankan DB Ingest -> IndoBERT/Gemini Labeling -> Parquet -> Publish...")
        from server_pipeline.orchestrator import pipeline_file_lock, _ingest_label_and_publish
        from server_pipeline.db_store import seed_from_parquet_if_empty

        target_plat_names = [PLATFORMS[k][0] for k in platform_keys]
        with pipeline_file_lock():
            seed_from_parquet_if_empty()
            _ingest_label_and_publish(
                platforms=target_plat_names,
                mode="backfill",
                rebuild_sna=not args.no_sna,
                dry_run=args.dry_run,
            )

    return results


def inspect_platform_cell_gaps(
    platform_keys: list[str],
    check_since: str,
    check_until: str,
    min_count: int = 1,
) -> dict[str, list[tuple[date, date]]]:
    """Mendeteksi rentang tanggal di mana sebuah platform memiliki < min_count baris di DB."""
    df_db, _ = _load_database_frame()
    s_bound = _parse_iso_date(check_since)
    u_bound = _parse_iso_date(check_until)
    if u_bound < s_bound:
        s_bound, u_bound = u_bound, s_bound
    all_days = [s_bound + timedelta(days=i) for i in range((u_bound - s_bound).days + 1)]

    grid = {}
    if not df_db.empty and "platform" in df_db.columns:
        dt_s = pd.to_datetime(df_db["_dt"].astype(str).str.replace(" WIB", "", regex=False), errors="coerce")
        m = dt_s.notna() & (dt_s.dt.date >= s_bound) & (dt_s.dt.date <= u_bound)
        if m.any():
            sub = pd.DataFrame({"d": dt_s[m].dt.date, "p": df_db.loc[m, "platform"].astype(str)})
            for (d_val, p_val), cnt in sub.groupby(["d", "p"]).size().items():
                grid[(d_val, p_val)] = int(cnt)

    per_plat_windows: dict[str, list[tuple[date, date]]] = {}
    for pk in platform_keys:
        p_name = PLATFORMS[pk][0]
        missing = [d for d in all_days if grid.get((d, p_name), 0) < min_count]
        if missing:
            per_plat_windows[pk] = _group_contiguous_dates(missing)
    return per_plat_windows


def run_platform_cell_backfill(platform_keys: list[str], args) -> dict:
    """Menjalankan penambalan otomatis hanya pada sel (Tanggal x Platform) yang masih 0 (< min_count)."""
    today_wib = datetime.now(WIB).date()
    s_str = args.since or "2026-11-05"
    u_str = args.until or today_wib.isoformat()
    min_cnt = max(1, int(getattr(args, "min_cell", 1) or 1))
    plan = inspect_platform_cell_gaps(platform_keys, s_str, u_str, min_count=min_cnt)

    if not plan:
        print(f"[CELL-FILL] Seluruh platform ({', '.join(PLATFORMS[k][0] for k in platform_keys)}) sudah terisi >= {min_cnt} data pada {s_str} s.d. {u_str}!")
        return {}

    if os.name != "nt":
        try:
            from server_pipeline.orchestrator import _configure_room_environment
            _configure_room_environment()
        except Exception:
            pass
    _global_bf_lock_fh = _acquire_global_backfill_lock()

    print("\n" + "=" * 72)
    print(f"SMART CELL-GAP BACKFILL — {PROJECT_LABEL} ({s_str} s.d. {u_str})")
    print("=" * 72)
    for pk, wins in plan.items():
        w_lbl = ", ".join(f"{a}" if a == b else f"{a}..{b}" for a, b in wins)
        print(f"  - {PLATFORMS[pk][0]:<10} : {len(wins)} jendela bolong -> {w_lbl}")
    print("=" * 72)

    results = {}
    touched_plats = []
    for pk, wins in plan.items():
        p_name = PLATFORMS[pk][0]
        touched_plats.append(p_name)
        for w_s, w_e in wins:
            _clear_overlapping_window_markers(w_s, w_e, [pk])
            if pk == "instagram":
                _reset_ig_phase1_flags()
            results[(str(w_s), str(w_e), pk)] = _run_one_platform(pk, w_s, w_e, args)

    if args.pipeline and touched_plats:
        print("\n[PIPELINE] Menjalankan DB Ingest -> IndoBERT/Gemini Labeling -> Parquet -> Publish...")
        from server_pipeline.orchestrator import pipeline_file_lock, _ingest_label_and_publish
        from server_pipeline.db_store import seed_from_parquet_if_empty

        with pipeline_file_lock():
            seed_from_parquet_if_empty()
            _ingest_label_and_publish(
                platforms=list(dict.fromkeys(touched_plats)),
                mode="backfill",
                rebuild_sna=not args.no_sna,
                dry_run=args.dry_run,
            )
    return results


def resolve_target_windows(args) -> list[tuple[date, date]]:
    """Menentukan list (start_date, end_date) dari --date, --dates, --since/--until, atau --fill-gaps."""
    today_wib = datetime.now(WIB).date()

    if args.fill_gaps:
        s_str = args.since or (today_wib - timedelta(days=45)).isoformat()
        u_str = args.until or (today_wib - timedelta(days=1)).isoformat()
        gap_info = inspect_date_gaps(s_str, u_str)
        target_dates = [d for d in gap_info["empty_dates"] if d <= _parse_iso_date(u_str)]
        if not target_dates:
            print(f"[INFO] Tidak ditemukan tanggal kosong pada rentang {s_str} s.d. {u_str}.")
            return []
        print(f"[AUTO-FILL] Ditemukan {len(target_dates)} tanggal kosong: {', '.join(str(d) for d in target_dates)}")
        return [(d, d) for d in target_dates] if args.per_day else _group_contiguous_dates(target_dates)

    explicit_dates: list[date] = []
    if args.date:
        for part in str(args.date).split(","):
            if part.strip():
                explicit_dates.append(_parse_iso_date(part))
    if args.dates:
        for tok in args.dates:
            for part in str(tok).split(","):
                if part.strip():
                    explicit_dates.append(_parse_iso_date(part))

    if explicit_dates:
        uniq = sorted(set(explicit_dates))
        return [(d, d) for d in uniq] if args.per_day else _group_contiguous_dates(uniq)

    if args.since or args.until:
        s_d = _parse_iso_date(args.since or args.until)
        u_d = _parse_iso_date(args.until) if args.until else s_d
        if u_d < s_d:
            s_d, u_d = u_d, s_d
        if args.per_day:
            return [(s_d + timedelta(days=i), s_d + timedelta(days=i)) for i in range((u_d - s_d).days + 1)]
        return [(s_d, u_d)]

    raise ValueError("Harap isi --check-gaps, --date, --dates, --since/--until, atau --fill-gaps.")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"Date-Targeted & Backfill Scraper ({PROJECT_LABEL})",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--check-gaps", "--gaps", action="store_true", help="Cek tanggal kosong di database lalu keluar")
    parser.add_argument("--fill-gaps", "--auto-fill", action="store_true", help="Otomatis deteksi tanggal kosong total lalu scrape")
    parser.add_argument("--fill-platform-gaps", "--fill-cells", action="store_true", help="Otomatis deteksi & tambal setiap sel (Tanggal x Platform) yang masih 0")
    parser.add_argument("--min-cell", type=int, default=1, help="Ambang minimal baris per sel untuk --fill-platform-gaps (default: 1)")
    parser.add_argument("--date", type=str, help="1 tanggal target atau daftar koma (YYYY-MM-DD)")
    parser.add_argument("--dates", nargs="+", help="Beberapa tanggal target (mis: --dates 2026-11-28 2026-11-29)")
    parser.add_argument("--since", type=str, help="Tanggal awal rentang (YYYY-MM-DD)")
    parser.add_argument("--until", type=str, help="Tanggal akhir rentang inklusif (YYYY-MM-DD)")
    parser.add_argument("--per-day", action="store_true", help="Jalankan terpisah per 1 hari alih-alih menggabung rentang berurutan")
    parser.add_argument("--platforms", "-p", type=str, default="all", help="all, fast, slow, atau koma: news,twitter,youtube,instagram,threads,tiktok,facebook")
    parser.add_argument("--topic", type=str, default=None, help="Filter topik opsional")
    parser.add_argument("--primary", action="store_true", help="Hanya pakai 1 keyword utama pertama per topik (cepat)")
    parser.add_argument("--no-abbrev", action="store_true", help="Hanya pakai keyword utama non-singkatan (tanpa PU/NU/PBNU/BAZNAS)")
    parser.add_argument("--keyword", "-k", type=str, default=None, help="Filter keyword spesifik dipisah koma")
    parser.add_argument("--all-keywords", action="store_true", help="Pakai seluruh keyword (termasuk turunan pada IG/Threads)")
    parser.add_argument("--target", type=int, default=None, help="Target kuota per keyword (opsional)")
    parser.add_argument("--timeout", type=int, default=10800, help="Batas waktu per platform per window dalam detik (default: 10800)")
    parser.add_argument("--parallel", action="store_true", help="Jalankan paralel per grup (cepat untuk Ubuntu Server)")
    parser.add_argument("--force-slice", action="store_true", help="Tetap aktifkan time-window slicing Twitter walau rentang <= 5 hari")
    parser.add_argument("--headless", dest="headless", action="store_true", default=None, help="Paksa Chrome headless")
    parser.add_argument("--no-headless", dest="headless", action="store_false", help="Tampilkan jendela Chrome (untuk login manual)")
    parser.add_argument("--pipeline", "--publish", action="store_true", help="Lanjutkan DB Ingest + Label IndoBERT/Gemini + Parquet + Publish data-live")
    parser.add_argument("--no-sna", action="store_true", help="Lewati rebuild graf SNA saat --pipeline aktif")
    parser.add_argument("--dry-run", action="store_true", help="Jika --pipeline aktif, jalankan lokal tanpa git push")
    return parser


def main(argv=None):
    _load_dotenv_safe()
    _STOP_EVENT.clear()

    def _on_sigterm(signum, frame):
        _terminate_all_active_procs()
        raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except Exception:
        pass

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.check_gaps:
        info = inspect_date_gaps(args.since, args.until)
        print_gap_report(info)
        return

    if getattr(args, "fill_platform_gaps", False):
        try:
            platform_keys = resolve_platform_keys(args.platforms)
            run_platform_cell_backfill(platform_keys, args)
        except KeyboardInterrupt:
            _terminate_all_active_procs()
            print("\n[STOPPED] Smart cell-gap scraper dihentikan dengan aman.")
            sys.exit(130)
        return

    try:
        windows = resolve_target_windows(args)
        platform_keys = resolve_platform_keys(args.platforms)
    except ValueError as e:
        parser.error(str(e))
        return

    if not windows:
        return

    try:
        run_backfill(windows, platform_keys, args)
    except KeyboardInterrupt:
        _terminate_all_active_procs()
        print("\n[STOPPED] Date-targeted scraper dihentikan dengan aman.")
        sys.exit(130)


if __name__ == "__main__":
    main()
