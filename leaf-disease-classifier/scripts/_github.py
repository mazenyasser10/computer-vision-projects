"""Tiny helpers to fetch a few files from a public GitHub repo without
cloning all of it: a blobless, shallow clone gives us the file list, and
each image is then fetched from raw.githubusercontent.com."""
from __future__ import annotations

import subprocess
import tempfile
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def list_tree(repo: str, branch: str, folder: str, cache: Path) -> list[str]:
    """Names of the files in `folder` of github.com/<repo> at `branch`."""
    clone = cache / repo.replace("/", "__")
    if not clone.exists():
        cache.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "-q", "--depth", "1", "--filter=blob:none",
             "--no-checkout", "--branch", branch,
             f"https://github.com/{repo}", str(clone)],
            check=True,
        )
    out = subprocess.run(
        ["git", "-C", str(clone), "ls-tree", "--name-only", f"HEAD:{folder}"],
        check=True, capture_output=True, text=True,
    ).stdout
    return [line for line in out.splitlines() if line]


def raw_url(repo: str, branch: str, path: str) -> str:
    return f"https://raw.githubusercontent.com/{repo}/{branch}/" + urllib.parse.quote(path)


def download_all(jobs: list[tuple[str, Path]], workers: int = 16) -> int:
    """Download (url, dest) pairs in parallel, skipping existing files."""
    def one(job):
        url, dest = job
        if dest.exists() and dest.stat().st_size > 0:
            return 0
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
            with urllib.request.urlopen(url, timeout=60) as r:
                tmp.write(r.read())
        Path(tmp.name).replace(dest)
        return 1

    with ThreadPoolExecutor(workers) as pool:
        return sum(pool.map(one, jobs))
