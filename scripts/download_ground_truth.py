"""List and download Midnight Sun Golf Course ground-truth terrain data.

Dataset: doi:10.18739/A2W37KX40 (Arctic Data Center, a DataONE member node).

Usage:
    uv run scripts/download_ground_truth.py --list
    uv run scripts/download_ground_truth.py                  # DTM + point cloud
    uv run scripts/download_ground_truth.py --select dtm     # just the DTM
    uv run scripts/download_ground_truth.py --allow-large    # skip the size guard
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from urllib.parse import quote

import httpx

BASE = "https://arcticdata.io/metacat/d1/mn/v2"
DOI = "doi:10.18739/A2W37KX40"
DEST = Path("data/raw/midnight_sun")
SIZE_GUARD_BYTES = 2 * 1024**3

# Selectable products -> predicate on fileName. The "Hillshade" DTM is a rendered
# image, not elevations, so "dtm" means the Ellipsoid_Height raster only.
SELECTORS = {
    "dtm": lambda n: "Digital_Terrain_Model" in n and "Ellipsoid_Height" in n,
    "pointcloud": lambda n: n.lower().endswith((".las", ".laz")),
    "dsm": lambda n: "Digital_Surface_Model" in n,
    "ortho": lambda n: "Orthomosaic" in n,
    "dtm-hillshade": lambda n: "Hillshade" in n,
    "metadata": lambda n: n.lower().endswith(".xml"),
}
DEFAULT_SELECT = ["dtm", "pointcloud"]


def list_package(client: httpx.Client, doi: str = DOI) -> list[dict]:
    """Query Solr for every object whose resource map is the package for `doi`."""
    params = {
        "q": f'resourceMap:"resource_map_{doi}"',
        "fl": "id,fileName,size,formatId,checksum,checksumAlgorithm",
        "rows": "1000",
        "wt": "json",
    }
    r = client.get(f"{BASE}/query/solr/", params=params)
    r.raise_for_status()
    docs = r.json()["response"]["docs"]
    return sorted(docs, key=lambda d: d.get("size", 0))


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024
    raise AssertionError


def print_table(docs: list[dict]) -> None:
    print(f"{'file name':<100} {'format':<28} {'size':>10}")
    for d in docs:
        print(f"{d.get('fileName', '?'):<100} {d['formatId']:<28} {human(d['size']):>10}")


def file_digest(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm.lower().replace("-", ""))
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def download(client: httpx.Client, doc: dict, dest_dir: Path) -> None:
    name, algo, expected = doc["fileName"], doc["checksumAlgorithm"], doc["checksum"]
    path = dest_dir / name
    if path.exists() and file_digest(path, algo) == expected:
        print(f"skip   {name} (exists, {algo} matches)")
        return

    url = f"{BASE}/object/{quote(doc['id'], safe='')}"
    part = path.with_suffix(path.suffix + ".part")
    print(f"get    {name} ({human(doc['size'])})")
    with client.stream("GET", url) as r:
        r.raise_for_status()
        with part.open("wb") as f:
            for chunk in r.iter_bytes(1024 * 1024):
                f.write(chunk)
    if (actual := file_digest(part, algo)) != expected:
        part.unlink()
        sys.exit(f"CHECKSUM MISMATCH for {name}: expected {expected}, got {actual}")
    part.rename(path)
    print(f"ok     {name} ({algo} verified)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--list", action="store_true", help="only print the package listing")
    ap.add_argument("--select", nargs="+", default=DEFAULT_SELECT, choices=sorted(SELECTORS))
    ap.add_argument("--dest", type=Path, default=DEST)
    ap.add_argument("--allow-large", action="store_true", help="allow selections over 2 GB")
    args = ap.parse_args()

    with httpx.Client(timeout=httpx.Timeout(30, read=300), follow_redirects=True) as client:
        docs = list_package(client)
        print_table(docs)
        if args.list:
            return

        chosen = [d for d in docs if any(SELECTORS[s](d.get("fileName", "")) for s in args.select)]
        total = sum(d["size"] for d in chosen)
        print(f"\nselected {len(chosen)} files, {human(total)}")
        if total > SIZE_GUARD_BYTES and not args.allow_large:
            sys.exit("Selection exceeds 2 GB; re-run with --allow-large to proceed.")

        args.dest.mkdir(parents=True, exist_ok=True)
        for d in chosen:
            download(client, d, args.dest)


if __name__ == "__main__":
    main()
