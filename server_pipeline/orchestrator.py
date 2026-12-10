"""
Master 24/7 Pipeline Orchestrator for LII (`server_pipeline/orchestrator.py`)
=============================================================================
Modes:
  --mode init     : Seeds SQLite warehouse from existing Parquet & tests `data-live` publish
  --mode fast30   : Runs every 30 mins at :15/:45 (News + X + Facebook -> IndoBERT/Gemini label -> Publish)
  --mode daily00  : Runs daily at 01:00 WIB (YouTube + IG + Threads + TikTok -> Label -> SNA Rebuild -> Publish)
  --mode retrain  : Runs weekly Sunday 03:30 WIB (Active-Learning IndoBERT fine-tuning `max_length=256`)

Options:
  --skip-scrape   : Skips browser/API scraping (useful to test ingest + labeling + publishing)
  --dry-run       : Tests pipeline end-to-end without pushing to remote GitHub
"""

import os
import sys
import glob
import time
import shutil
import signal
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

try:
    from dotenv import load_dotenv
    env_p = os.path.join(ROOT_DIR, ".env")
    if os.path.exists(env_p):
        load_dotenv(env_p)
except Exception:
    env_p = os.path.join(ROOT_DIR, ".env")
    if os.path.exists(env_p):
        with open(env_p, "r", encoding="utf-8", errors="ignore") as _ef:
            for _line in _ef:
                _s = _line.strip()
                if _s and not _s.startswith("#") and "=" in _s:
                    _k, _v = _s.split("=", 1)
                    os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

from server_pipeline.db_store import (
    seed_from_parquet_if_empty,
    ingest_scraped_csvs,
    fetch_unlabeled_posts,
    save_predictions,
    export_active_parquet,
    SCRAPE_DIR,
)
from server_pipeline.labeler_engine import label_unlabeled_batch
from server_pipeline.sna_builder import rebuild_all_sna_graphs
from server_pipeline.publisher import write_live_manifest, publish_to_data_live_branch

WIB = timezone(timedelta(hours=7))
COLAB_DIR = os.path.join(ROOT_DIR, "colab_cells")
LOCK_PATH = os.path.join(ROOT_DIR, "data", ".pipeline_orchestrator_lii.lock")


@contextmanager
def pipeline_file_lock(lock_path: str = LOCK_PATH, wait_seconds: int = 11500):
    """Cross-platform process lock so daily and fast jobs queue safely."""
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)
    fh = open(lock_path, "a+")
    start_t = time.time()
    acquired = False
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except (OSError, IOError):
                if time.time() - start_t >= wait_seconds:
                    raise TimeoutError("Pipeline lock timeout: job LII sebelumnya masih berjalan.")
                time.sleep(5.0)
        fh.seek(0)
        fh.truncate()
        fh.write(f"pid={os.getpid()} started={datetime.now(WIB).isoformat()}\n")
        fh.flush()
        yield
    finally:
        if acquired:
            try:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
        fh.close()


def _reset_same_day_window_markers(mode: str = "all"):
    pats = []
    if mode in ("all", "fast30"):
        pats.append(".twitter_windows_done*.json")
    if mode in ("all", "daily00"):
        pats.append(".youtube_windows_done*.json")
    for pat in pats:
        for p in glob.glob(os.path.join(SCRAPE_DIR, pat)):
            try:
                os.remove(p)
            except Exception:
                pass


def _run_scraper_script(script_name: str, extra_args: list, env_overrides: dict, timeout_sec: int) -> bool:
    script_path = os.path.join(COLAB_DIR, script_name)
    if not os.path.exists(script_path):
        print(f"[SCRAPER SKIP] {script_path} belum ditemukan di server.")
        return False

    env = os.environ.copy()
    env.update({k: str(v) for k, v in env_overrides.items()})
    env["HEADLESS"] = "1"
    env["PROJECT_MODE"] = "LII"
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [sys.executable, script_path] + list(extra_args)
    if (
        os.name != "nt"
        and any(k in script_name for k in ("twitter", "facebook", "instagram", "threads", "tiktok"))
        and not env.get("DISPLAY")
    ):
        xvfb_bin = shutil.which("xvfb-run")
        if xvfb_bin:
            cmd = [xvfb_bin, "-a", "--server-args=-screen 0 1920x1080x24"] + cmd
    print(f"\n[SCRAPER START] {' '.join([script_name] + extra_args)} (timeout={timeout_sec}s)", flush=True)
    t0 = time.time()
    proc = None
    try:
        popen_kw = dict(cwd=COLAB_DIR, env=env)
        if os.name != "nt":
            popen_kw["start_new_session"] = True
        proc = subprocess.Popen(cmd, **popen_kw)
        rc = proc.wait(timeout=timeout_sec)
        dt = time.time() - t0
        print(f"[SCRAPER END] {script_name} exit={rc} ({dt:.1f}s)", flush=True)
        return rc == 0
    except subprocess.TimeoutExpired:
        print(
            f"[SCRAPER TIMEOUT] {script_name} melewati batas {timeout_sec}s -> menghentikan proses grup dengan aman (CSV atomik & kursor relay tetap aman).",
            flush=True,
        )
        if proc is not None:
            try:
                if os.name != "nt":
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    time.sleep(2.0)
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                else:
                    proc.kill()
            except Exception:
                pass
        return False
    except Exception as e:
        print(f"[SCRAPER ERROR] {script_name}: {e}", flush=True)
        return False


def _run_scrapers_parallel(specs: list, stagger_sec: float = 6.0) -> dict:
    """
    Runs multiple independent platform scrapers concurrently.
    Each spec: (label, callable_fn) or (script_name, extra_args, env_overrides, timeout_sec).
    """
    results = {}

    def _launch(idx: int, item: tuple):
        if idx > 0 and stagger_sec > 0:
            time.sleep(idx * stagger_sec)
        if len(item) == 2 and callable(item[1]):
            lbl, fn = item
            return lbl, bool(fn())
        s_name, s_args, s_env, s_timeout = item
        return s_name, _run_scraper_script(s_name, s_args, s_env, timeout_sec=s_timeout)

    with ThreadPoolExecutor(max_workers=max(1, len(specs))) as pool:
        futs = [pool.submit(_launch, idx, sp) for idx, sp in enumerate(specs)]
        for f in as_completed(futs):
            try:
                k, ok = f.result()
                results[k] = ok
            except Exception as exc:
                print(f"[PARALLEL SCRAPER ERROR] {exc}", flush=True)
    return results


def _ingest_label_and_publish(platforms: list, mode: str, rebuild_sna: bool, dry_run: bool):
    stats = ingest_scraped_csvs(platforms=platforms)
    print(f"[DB INGEST] Baru masuk={stats['inserted_new']:,} | Engagement diperbarui={stats['updated_existing']:,} | Ditolak(nyasar)={stats.get('rejected_irrelevant', 0):,} | Detail={stats['by_platform']}")

    unlabeled = fetch_unlabeled_posts(limit=10_000)
    al_saved = 0
    if unlabeled:
        print(f"[LABELER] Memproses {len(unlabeled):,} postingan baru LII dengan IndoBERT CPU + Guardrail + 8-Key Gemini...")
        labeled_payloads, al_saved = label_unlabeled_batch(unlabeled)
        saved_n = save_predictions(labeled_payloads)
        print(f"[LABELER OK] {saved_n:,} postingan selesai dilabeli | +{al_saved} sampel sulit masuk tabungan Gold Standard!")
    else:
        print("[LABELER] Tidak ada postingan baru yang belum berlabel (0 antrean).")

    df_active = export_active_parquet()
    if df_active.empty:
        print("[EXPORT WARN] Korpus aktif LII kosong.")
        return

    if rebuild_sna or (stats["inserted_new"] > 0 and mode == "daily00"):
        print("[SNA] Membangun ulang graf SNA Multi-Layer LII (.gexf & _sna_summary.json di sna/output/)...")
        sna_res = rebuild_all_sna_graphs(df_active)
        for k, v in sna_res.items():
            print(f"  [SNA {k}] Nodes={v['total_nodes']:,}, Edges={v['total_edges']:,}")

    min_d = str(df_active["date_str"].min())
    max_d = str(df_active["date_str"].max())
    manifest = write_live_manifest(len(df_active), min_d, max_d, mode=mode)
    publish_to_data_live_branch(manifest, dry_run=dry_run)


ROOM_SLUG = "lii"


def _configure_room_environment() -> str:
    """
    Isolates HOME, XDG cache/config, and TMPDIR inside `~/rooms/lii` on Linux
    so browser profiles, chromedriver patches, and /tmp never collide with KemenPU.
    """
    if os.name == "nt":
        return os.path.expanduser("~")
    parent_dir = os.path.abspath(os.path.join(ROOT_DIR, ".."))
    rooms_root = os.path.join(parent_dir, "rooms")
    room_home = os.environ.get("SNA_ROOM_HOME") or os.path.join(rooms_root, ROOM_SLUG)
    room_tmp = os.path.join(room_home, "tmp")
    locks_dir = os.environ.get("SNA_ROOM_LOCK_DIR") or os.path.join(rooms_root, "_locks")
    hf_home = os.environ.get("HF_HOME") or os.path.join(parent_dir, ".cache", "huggingface")

    for d in (
        room_home,
        room_tmp,
        locks_dir,
        hf_home,
        os.path.join(room_home, ".config"),
        os.path.join(room_home, ".cache"),
        os.path.join(room_home, ".local", "share"),
    ):
        os.makedirs(d, exist_ok=True)

    os.environ["HOME"] = room_home
    os.environ["TMPDIR"] = room_tmp
    os.environ["XDG_CONFIG_HOME"] = os.path.join(room_home, ".config")
    os.environ["XDG_CACHE_HOME"] = os.path.join(room_home, ".cache")
    os.environ["XDG_DATA_HOME"] = os.path.join(room_home, ".local", "share")
    os.environ["HF_HOME"] = hf_home
    os.environ["SNA_ROOM_HOME"] = room_home
    os.environ["SNA_ROOM_LOCK_DIR"] = locks_dir
    return room_home


def _cleanup_room_chrome_caches(room_home: str, profile_globs: list | None = None):
    """Prunes disposable Chrome cache folders for finished mode profiles without touching cookies/sessions."""
    if os.name == "nt" or not room_home or not os.path.isdir(room_home):
        return
    globs = profile_globs or [".*scraper_profile*"]
    removed = 0
    for gpat in globs:
        for prof in glob.glob(os.path.join(room_home, gpat)):
            if any(os.path.lexists(os.path.join(prof, lk)) for lk in ("SingletonLock", "SingletonCookie", "SingletonSocket")):
                continue
            for rel in (
                os.path.join("Default", "Cache"),
                os.path.join("Default", "Code Cache"),
                os.path.join("Default", "GPUCache"),
                os.path.join("Default", "Service Worker", "CacheStorage"),
                "ShaderCache",
                "GrShaderCache",
            ):
                target = os.path.join(prof, rel)
                if os.path.isdir(target):
                    try:
                        shutil.rmtree(target, ignore_errors=True)
                        removed += 1
                    except Exception:
                        pass
    if removed:
        print(f"[ROOM CLEANUP] {removed} cache Chrome lama di '{ROOM_SLUG}' dibersihkan (cookies tetap aman).")


def _compute_until_0600_seconds(now_wib: datetime) -> int:
    """Computes scraper deadline (~05:45 WIB cutoff) when daily00 starts at midnight."""
    target_end = now_wib.replace(hour=5, minute=45, second=0, microsecond=0)
    if now_wib.hour >= 6:
        target_end = target_end + timedelta(days=1)
    rem = int((target_end - now_wib).total_seconds())
    return max(3600, min(20400, rem))


def main():
    parser = argparse.ArgumentParser(description="LII 24/7 Automated Scraping + IndoBERT + SNA Orchestrator")
    parser.add_argument("--mode", choices=["init", "fast30", "daily00", "retrain", "backfill"], required=True)
    parser.add_argument("--skip-scrape", action="store_true", help="Lewati tahap scraping, langsung ingest + label + publish")
    parser.add_argument("--dry-run", action="store_true", help="Uji lokal tanpa git push ke GitHub")
    parser.add_argument("--date", type=str, default=None, help="[backfill] 1 tanggal target (YYYY-MM-DD)")
    parser.add_argument("--dates", nargs="+", default=None, help="[backfill] Beberapa tanggal target")
    parser.add_argument("--since", type=str, default=None, help="[backfill] Tanggal awal rentang (YYYY-MM-DD)")
    parser.add_argument("--until", type=str, default=None, help="[backfill] Tanggal akhir rentang (YYYY-MM-DD)")
    parser.add_argument("--fill-gaps", action="store_true", help="[backfill] Otomatis cari & isi tanggal kosong di database")
    parser.add_argument("--platforms", type=str, default="all", help="[backfill] all/fast/slow atau koma daftar platform")
    parser.add_argument("--topic", type=str, default=None, help="[backfill] Filter topik opsional")
    parser.add_argument("--target", type=int, default=None, help="[backfill] Target kuota per keyword")
    parser.add_argument("--per-day", action="store_true", help="[backfill] Jalankan per hari secara terpisah")
    parser.add_argument("--sequential", action="store_true", help="[backfill] Jalankan sekuensial (default backfill server: paralel)")
    args = parser.parse_args()

    now_wib = datetime.now(WIB)
    room_home = _configure_room_environment()
    print("=" * 72)
    print(f"LII AUTO-PIPELINE | MODE={args.mode.upper()} | ROOM={room_home} | {now_wib.strftime('%Y-%m-%d %H:%M:%S WIB')}")
    print("=" * 72)

    with pipeline_file_lock():
        seeded = seed_from_parquet_if_empty()
        print(f"[DB READY] Total korpus di SQLite warehouse LII: {seeded:,} baris")

    if args.mode == "init":
        with pipeline_file_lock():
            df_active = export_active_parquet()
            rebuild_all_sna_graphs(df_active)
            manifest = write_live_manifest(
                len(df_active), str(df_active["date_str"].min()), str(df_active["date_str"].max()), mode="init"
            )
            publish_to_data_live_branch(manifest, dry_run=args.dry_run)
        return

    if args.mode == "fast30":
        # Siklus 30 Menit (:15 & :45 24 Jam): News + X + Facebook PARALEL (bebas jalan bareng daily00)
        since_d = (now_wib - timedelta(days=1)).strftime("%Y-%m-%d")
        until_d = now_wib.strftime("%Y-%m-%d")
        if not args.skip_scrape:
            _reset_same_day_window_markers("fast30")
            fast_target = os.environ.get("FAST30_TARGET_RESULTS", "200")
            news_target = os.environ.get("FAST30_NEWS_TARGET_RESULTS", "300")
            fast_env = {
                "SCRAPE_SINCE": since_d,
                "SCRAPE_UNTIL": until_d,
                "TARGET_RESULTS": fast_target,
                "COOLDOWN_STAGES": "60,120",
            }

            _run_scrapers_parallel(
                [
                    ("run_news_only.py", [], {**fast_env, "TARGET_RESULTS": news_target}, 480),
                    ("run_twitter_only.py", ["--no-slice", "--relay"], {**fast_env, "TW_RELAY": "1", "TW_RELAY_MAX_KWS": os.environ.get("FAST30_TW_RELAY_KWS", "4")}, 660),
                    ("run_facebook_only.py", ["--relay"], {**fast_env, "FB_RELAY": "1", "FB_RELAY_MAX_KWS": os.environ.get("FAST30_FB_RELAY_KWS", "4")}, int(os.environ.get("FAST30_FB_TIMEOUT", "720"))),
                ],
                stagger_sec=6.0,
            )
            _cleanup_room_chrome_caches(room_home, [".*tw_scraper_profile*", ".*facebook_scraper_profile*"])

        with pipeline_file_lock():
            _ingest_label_and_publish(
                platforms=["News", "Twitter", "Facebook"],
                mode="fast30",
                rebuild_sna=False,
                dry_run=args.dry_run,
            )

    elif args.mode == "daily00":
        # Siklus Malam 00:00 s.d. 06:00 WIB (Paralel dengan KemenPU & fast30): YT, IG, Threads, TikTok
        since_d = (now_wib - timedelta(days=2)).strftime("%Y-%m-%d")
        until_d = now_wib.strftime("%Y-%m-%d")
        if not args.skip_scrape:
            _reset_same_day_window_markers("daily00")
            daily_quota = os.environ.get("DAILY00_TARGET_RESULTS", "400")
            daily_max = int(os.environ.get("DAILY00_MAX_SCRAPE_SEC") or _compute_until_0600_seconds(now_wib))
            daily_env = {
                "SCRAPE_SINCE": since_d,
                "SCRAPE_UNTIL": until_d,
                "TARGET_RESULTS": daily_quota,
                "ACCOUNT_LOCK_WAIT_SEC": os.environ.get("DAILY00_LOCK_WAIT_SEC", "10800"),
            }
            _run_scrapers_parallel(
                [
                    ("run_youtube_only.py", [], daily_env, min(5400, daily_max)),
                    ("run_instagram_only.py", [f"--limit={daily_quota}"], daily_env, daily_max),
                    ("run_threads_only.py", [f"--limit={daily_quota}"], daily_env, min(14400, daily_max)),
                    ("run_tiktok_only.py", [], daily_env, daily_max),
                ],
                stagger_sec=6.0,
            )
            _cleanup_room_chrome_caches(room_home, [".*ig_scraper_profile*", ".*threads_scraper_profile*", ".*tiktok_scraper_profile*"])

        with pipeline_file_lock():
            _ingest_label_and_publish(
                platforms=["YouTube", "Instagram", "Threads", "TikTok"],
                mode="daily00",
                rebuild_sna=True,
                dry_run=args.dry_run,
            )

    elif args.mode == "retrain":
        with pipeline_file_lock():
            from server_pipeline.weekly_retrain import run_weekly_retraining
            res = run_weekly_retraining(epochs=3)
            print(f"[RETRAIN SUMMARY] {res}")

    elif args.mode == "backfill":
        import run_date_scraper
        bk_argv = []
        if args.date:
            bk_argv += ["--date", args.date]
        if args.dates:
            bk_argv += ["--dates"] + list(args.dates)
        if args.since:
            bk_argv += ["--since", args.since]
        if args.until:
            bk_argv += ["--until", args.until]
        if args.fill_gaps or (not args.date and not args.dates and not args.since and not args.until):
            bk_argv.append("--fill-gaps")
        if args.platforms:
            bk_argv += ["--platforms", args.platforms]
        if args.topic:
            bk_argv += ["--topic", args.topic]
        if args.target is not None:
            bk_argv += ["--target", str(args.target)]
        if args.per_day:
            bk_argv.append("--per-day")
        if not args.sequential:
            bk_argv.append("--parallel")
        bk_argv.append("--pipeline")
        if args.dry_run:
            bk_argv.append("--dry-run")
        run_date_scraper.main(bk_argv)


if __name__ == "__main__":
    main()
