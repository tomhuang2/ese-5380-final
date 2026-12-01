"""Download the UCI Air Quality archive, verify its SHA-256, and extract the CSV.

Usage: python scripts/download_air_quality.py
Source: https://archive.ics.uci.edu/dataset/360/air+quality (CC BY 4.0; cite De Vito et al., 2008).
Files land in data/raw/air_quality/ (archive) and data/raw/air_quality/extracted/ (CSV only).
"""
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import CSV_NAME, CSV_SHA256, RAW_DIR, URL, ZIP_NAME, ZIP_SHA256, sha256  # noqa: E402

RAW_DIR.mkdir(parents=True, exist_ok=True)
zip_path = RAW_DIR / ZIP_NAME
if not zip_path.exists():
    req = urllib.request.Request(URL, headers={"User-Agent": "ese5380-course-project"})
    with urllib.request.urlopen(req, timeout=60) as r:
        zip_path.write_bytes(r.read())
if sha256(zip_path) != ZIP_SHA256:
    raise SystemExit(f"{zip_path}: SHA-256 mismatch (expected {ZIP_SHA256}); the upstream file may have changed.")
out = RAW_DIR / "extracted"
out.mkdir(exist_ok=True)
with zipfile.ZipFile(zip_path) as z:
    z.extract(CSV_NAME, out)                 # extract only the CSV, by its exact name
csv_path = out / CSV_NAME
if sha256(csv_path) != CSV_SHA256:
    raise SystemExit(f"{csv_path}: SHA-256 mismatch (expected {CSV_SHA256}).")
print(f"verified {zip_path} and {csv_path}")
