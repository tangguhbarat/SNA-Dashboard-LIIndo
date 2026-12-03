"""
Bloat-Free `data-live` Branch Publisher for LII (`tangguhbarat/SNA-Dashboard-LIIndo`)
=====================================================================================
Creates a single parentless Git commit containing ONLY the fresh runtime data files
(`data/enriched_corpus_for_sna.parquet`, `sna/output/*_sna_*.gexf`,
`sna/output/*_sna_summary.json`, `data/live_manifest.json`) and force-pushes it to
`refs/heads/data-live`.
"""

import os
import re
import json
import tempfile
import subprocess
from datetime import datetime, timezone, timedelta

WIB = timezone(timedelta(hours=7))
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT_DIR, "data")
MANIFEST_PATH = os.path.join(DATA_DIR, "live_manifest.json")

LIVE_DATA_FILES = [
    "data/live_manifest.json",
    "data/enriched_corpus_for_sna.parquet",
    "data/emotion_9_metadata.json",
    "sna/output/all_topics_sna_by_sentiment.gexf",
    "sna/output/all_topics_sna_summary.json",
    "sna/output/nahdlatul_ulama_sna_by_sentiment.gexf",
    "sna/output/nahdlatul_ulama_sna_summary.json",
    "sna/output/muhammadiyah_sna_by_sentiment.gexf",
    "sna/output/muhammadiyah_sna_summary.json",
    "sna/output/baznas_sna_by_sentiment.gexf",
    "sna/output/baznas_sna_summary.json",
]


def write_live_manifest(total_rows: int, min_date: str, max_date: str, mode: str = "fast30") -> dict:
    os.makedirs(DATA_DIR, exist_ok=True)
    manifest = {
        "project": "LII",
        "updated_at_wib": datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB"),
        "updated_epoch": int(datetime.now(WIB).timestamp()),
        "pipeline_mode": mode,
        "total_rows": int(total_rows),
        "min_date": str(min_date),
        "max_date": str(max_date),
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def _resolve_push_remote_url() -> str:
    pat = (os.environ.get("GITHUB_PAT") or os.environ.get("GITHUB_TOKEN") or "").strip()
    repo_slug = (os.environ.get("GITHUB_REPO") or "tangguhbarat/SNA-Dashboard-LIIndo").strip()
    repo_slug = repo_slug.replace("https://github.com/", "").replace(".git", "").strip("/")
    if pat:
        return f"https://x-access-token:{pat}@github.com/{repo_slug}.git"

    res = subprocess.run(
        ["git", "-C", ROOT_DIR, "remote", "get-url", "origin"],
        capture_output=True, text=True, check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        return res.stdout.strip()
    return f"https://github.com/{repo_slug}.git"


def publish_to_data_live_branch(manifest: dict, dry_run: bool = False) -> bool:
    existing_rel_paths = [
        rel for rel in LIVE_DATA_FILES
        if os.path.exists(os.path.join(ROOT_DIR, *rel.split("/")))
    ]
    if not existing_rel_paths:
        print("[PUBLISH] Tidak ada file data untuk dipublikasikan.")
        return False

    tmp_fd, tmp_idx_path = tempfile.mkstemp(prefix="lii_live_idx_")
    os.close(tmp_fd)
    if os.path.exists(tmp_idx_path):
        os.remove(tmp_idx_path)

    env = os.environ.copy()
    env["GIT_INDEX_FILE"] = tmp_idx_path
    env["GCM_INTERACTIVE"] = "never"
    env["GIT_TERMINAL_PROMPT"] = "0"

    try:
        subprocess.run(
            ["git", "-C", ROOT_DIR, "add", "-f", "--"] + existing_rel_paths,
            env=env, check=True, capture_output=True, text=True,
        )
        tree_sha = subprocess.check_output(
            ["git", "-C", ROOT_DIR, "write-tree"],
            env=env, text=True,
        ).strip()

        msg = (
            f"chore(data-live): auto-sync LII {manifest.get('total_rows', 0):,} rows "
            f"({manifest.get('updated_at_wib', '')})"
        )
        commit_env = env.copy()
        commit_env.setdefault("GIT_AUTHOR_NAME", "LII Auto-Pipeline")
        commit_env.setdefault("GIT_AUTHOR_EMAIL", "pipeline@lii.local")
        commit_env.setdefault("GIT_COMMITTER_NAME", "LII Auto-Pipeline")
        commit_env.setdefault("GIT_COMMITTER_EMAIL", "pipeline@lii.local")

        commit_sha = subprocess.check_output(
            ["git", "-C", ROOT_DIR, "commit-tree", tree_sha, "-m", msg],
            env=commit_env, text=True,
        ).strip()

        if dry_run:
            print(f"[PUBLISH DRY-RUN] Root tree={tree_sha[:10]} commit={commit_sha[:10]} ({len(existing_rel_paths)} files)")
            return True

        remote_url = _resolve_push_remote_url()
        push_res = subprocess.run(
            ["git", "-C", ROOT_DIR, "push", "--force", remote_url, f"{commit_sha}:refs/heads/data-live"],
            env=env, capture_output=True, text=True, timeout=240,
        )
        if push_res.returncode != 0:
            err_safe = re.sub(r"x-access-token:[^@]+@", "x-access-token:***@", push_res.stderr or "")
            print(f"[PUBLISH WARN] Gagal push ke branch data-live: {err_safe.strip()}")
            return False

        print(f"[PUBLISH OK] Tersinkron ke branch `data-live` (commit {commit_sha[:8]}, {manifest.get('total_rows', 0):,} baris).")
        return True
    finally:
        if os.path.exists(tmp_idx_path):
            try:
                os.remove(tmp_idx_path)
            except Exception:
                pass
