"""Step 1: download the Cricsheet zips and unzip them into data/raw/<name>/.

Usage (from the repo root):
    python -m src.download
Expected output (counts grow as Cricsheet adds matches):
    ipl: 1243 match files in data/raw/ipl
    t20i: 3685 match files in data/raw/t20i
    t20i_women: 2257 match files in data/raw/t20i_women
"""
import urllib.request
import zipfile

from src.config import RAW_DIR, SOURCES


def download_and_unzip(name: str, url: str) -> int:
    """Download one zip, extract it to RAW_DIR/name, return the number of JSON files."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / f"{name}.zip"
    out_dir = RAW_DIR / name
    if not zip_path.exists():  # skip the download if we already have it
        print(f"downloading {url} ...")
        urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    return len(list(out_dir.glob("*.json")))


if __name__ == "__main__":
    for name, url in SOURCES.items():
        n = download_and_unzip(name, url)
        print(f"{name}: {n} match files in data/raw/{name}")
