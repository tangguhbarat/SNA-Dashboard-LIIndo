"""
Audit & Pembersihan Data Tidak Relevan (SQLite Warehouse & Parquet)
====================================================================
Mengidentifikasi konten di luar topik penelitian (nyasar / asing / homonim / spam),
menyimpan arsip karantina (data/quarantined_irrelevant_*.parquet) agar bisa dipulihkan,
menghapus dari database aktif, dan opsional me-rebuild SNA + publish ke `data-live`.

Penggunaan:
  python clean_irrelevant_data.py                  # Audit saja (dry-run, tidak mengubah data)
  python clean_irrelevant_data.py --apply          # Hapus dari SQLite + ekspor Parquet bersih
  python clean_irrelevant_data.py --apply --publish # Bersihkan DB + rebuild SNA + push data-live
"""

import os
import sys
import sqlite3
import argparse
from datetime import datetime, timezone, timedelta

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import pandas as pd

WIB = timezone(timedelta(hours=7))
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

IS_LII = (
    os.path.exists(os.path.join(DATA_DIR, "lii_master.db"))
    or "LII" in os.path.basename(ROOT_DIR).upper()
)
PROJECT_LABEL = "LII" if IS_LII else "KEMENPU"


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


def _sqlite_row_count(db_path: str) -> int:
    if not os.path.exists(db_path) or os.path.getsize(db_path) == 0:
        return 0
    try:
        con = sqlite3.connect(db_path, timeout=15.0)
        cnt = int(con.execute("SELECT COUNT(*) FROM posts").fetchone()[0])
        con.close()
        return cnt
    except Exception:
        return 0


def _audit_or_clean_parquet(parquet_path: str, apply_changes: bool = False) -> dict:
    """Fallback pembersihan/audit langsung pada Parquet jika SQLite DB belum terisi."""
    from server_pipeline import db_store

    if not os.path.exists(parquet_path):
        return {"total": 0, "kept": 0, "removed": 0, "by_reason": {}, "by_platform": {}, "quarantine_path": None, "samples": []}

    df = pd.read_parquet(parquet_path)
    keep_mask = []
    reason_counts = {}
    plat_counts = {}
    samples = []

    if IS_LII:
        rel_fn = db_store._get_lii_relevance_fn()
        for row in df.to_dict("records"):
            txt = str(row.get("raw_content") or row.get("cleaned_content") or "").strip()
            tp = db_store.normalize_lii_topic(row.get("topic", ""), row.get("keyword", ""), txt) or "Nahdlatul_Ulama"
            kw = str(row.get("keyword") or "")
            pl = str(row.get("platform") or "Unknown")
            ok, _, reason = db_store.evaluate_lii_relevance(txt, topic_hint=tp, keyword=kw, platform=pl, rel_fn=rel_fn)
            keep_mask.append(ok)
            if not ok:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
                plat_counts[pl] = plat_counts.get(pl, 0) + 1
                if len(samples) < 10:
                    samples.append((pl, str(row.get("date_str") or ""), f"{tp}:{reason}", txt[:130]))
    else:
        det_fn = db_store._get_pu_detect_topic()
        for row in df.to_dict("records"):
            txt = str(row.get("raw_content") or row.get("cleaned_content") or "").strip()
            pl = str(row.get("platform") or "Unknown")
            ok, _, reason = db_store.evaluate_pu_relevance(txt, detect_topic_fn=det_fn)
            keep_mask.append(ok)
            if not ok:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
                plat_counts[pl] = plat_counts.get(pl, 0) + 1
                if len(samples) < 10:
                    samples.append((pl, str(row.get("date_str") or ""), reason, txt[:130]))

    keep_s = pd.Series(keep_mask, index=df.index)
    removed_cnt = int((~keep_s).sum())
    q_path = None
    if apply_changes and removed_cnt > 0:
        ts = datetime.now(WIB).strftime("%Y%m%d_%H%M%S")
        q_path = os.path.join(DATA_DIR, f"quarantined_irrelevant_{ts}.parquet")
        df[~keep_s].to_parquet(q_path, index=False)
        tmp_pq = parquet_path + ".tmp"
        comp_kw = {"compression": "zstd", "compression_level": 9} if IS_LII else {}
        df[keep_s].to_parquet(tmp_pq, index=False, **comp_kw)
        os.replace(tmp_pq, parquet_path)

    return {
        "total": len(df),
        "kept": len(df) - removed_cnt,
        "removed": removed_cnt,
        "by_reason": reason_counts,
        "by_platform": plat_counts,
        "quarantine_path": q_path,
        "samples": samples,
    }


def main(argv=None):
    _load_dotenv_safe()
    parser = argparse.ArgumentParser(description=f"Audit & Hapus Data Tidak Relevan ({PROJECT_LABEL})")
    parser.add_argument("--apply", action="store_true", help="Eksekusi karantina & penghapusan dari SQLite + Parquet")
    parser.add_argument("--publish", action="store_true", help="Rebuild SNA & push data bersih ke branch data-live (butuh --apply)")
    parser.add_argument("--parquet-only", action="store_true", help="Audit/bersihkan file Parquet langsung tanpa menyentuh SQLite")
    args = parser.parse_args(argv)

    from server_pipeline import db_store
    from server_pipeline.orchestrator import pipeline_file_lock, _configure_room_environment

    if os.name != "nt":
        _configure_room_environment()

    sqlite_cnt = 0 if args.parquet_only else _sqlite_row_count(db_store.DB_PATH)
    pq_exists = os.path.exists(db_store.PARQUET_PATH)
    mode_lbl = "EKSEKUSI PEMBERSIHAN" if args.apply else "AUDIT DRY-RUN (DATA TIDAK DIUBAH)"

    print("=" * 72)
    print(f"SORTING & PEMBERSIHAN DATA TIDAK RELEVAN — {PROJECT_LABEL}")
    print(f"Mode : {mode_lbl}")
    print("=" * 72)

    if sqlite_cnt > 0 and not args.parquet_only:
        src_lbl = f"SQLite ({os.path.basename(db_store.DB_PATH)})"
        with pipeline_file_lock():
            db_store.seed_from_parquet_if_empty()
            res = db_store.prune_irrelevant_posts(dry_run=not args.apply)
            if args.apply and args.publish:
                from server_pipeline.sna_builder import rebuild_all_sna_graphs
                from server_pipeline.publisher import write_live_manifest, publish_to_data_live_branch

                df_active = pd.read_parquet(db_store.PARQUET_PATH)
                if not df_active.empty:
                    print("[SNA] Membangun ulang graf SNA dari data bersih...")
                    sna_res = rebuild_all_sna_graphs(df_active)
                    for k, v in sna_res.items():
                        print(f"  [SNA {k}] Nodes={v['total_nodes']:,}, Edges={v['total_edges']:,}")
                    min_d = str(df_active["date_str"].min())
                    max_d = str(df_active["date_str"].max())
                    manifest = write_live_manifest(len(df_active), min_d, max_d, mode="clean")
                    publish_to_data_live_branch(manifest, dry_run=False)
    elif pq_exists:
        src_lbl = "Parquet (enriched_corpus_for_sna.parquet)"
        res = _audit_or_clean_parquet(db_store.PARQUET_PATH, apply_changes=args.apply)
    else:
        print("[WARN] Tidak ditemukan SQLite maupun Parquet untuk diaudit.")
        return

    pct_rem = (res["removed"] / max(1, res["total"])) * 100
    print(f"Sumber          : {src_lbl}")
    print(f"Total Sebelum   : {res['total']:,} baris")
    print(f"Relevan (Disimpan): {res['kept']:,} baris")
    print(f"Tidak Relevan   : {res['removed']:,} baris ({pct_rem:.2f}%)")
    if res.get("reconciled"):
        print(f"Rekonsiliasi Topik: {res['reconciled']:,} baris diperbaiki label topiknya")
    if res["by_platform"]:
        print("Per Platform    :", res["by_platform"])
    if res["by_reason"]:
        print("Per Alasan      :", res["by_reason"])
    if res.get("quarantine_path"):
        print(f"Backup Karantina: {res['quarantine_path']}")
    if res["samples"]:
        print("\nContoh Konten Tidak Relevan (maks 10):")
        for idx, (pl, dt_s, rsn, snp) in enumerate(res["samples"], 1):
            print(f"  {idx:2d}. [{pl} | {dt_s} | {rsn}] {snp!r}")
    if not args.apply and res["removed"] > 0:
        print("\nUntuk langsung menghapus & update dashboard live di Ubuntu, jalankan:")
        print("  .venv/bin/python clean_irrelevant_data.py --apply --publish")
    print("=" * 72)


if __name__ == "__main__":
    main()
