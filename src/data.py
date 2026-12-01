"""UCI Air Quality loader (UCI ML Repository dataset 360; De Vito et al., 2008).

Hourly averaged responses of five metal-oxide chemical sensors and reference analyser
concentrations from a device deployed in an Italian city, March 2004 - April 2005.
The raw CSV is semicolon-delimited, uses comma decimals, marks missing values with -200,
and ends with empty columns and blank rows.

Target used in this project: ``PT08.S1(CO)``, the tin-oxide sensor's hourly averaged
response (nominally CO-targeted).  It is a *sensor response*, not a CO concentration.

Causal missing-data rule: a missing target is never scored and never fed to a detector or
filter update.  Lag features use the series forward-filled from earlier observations only
(``causal_ffill``); nothing is ever back-filled from a later value.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"
RAW_DIR = Path("data/raw/air_quality")
ZIP_NAME = "air_quality.zip"
CSV_NAME = "AirQualityUCI.csv"
ZIP_SHA256 = "d4a64013fb385288a8a48d9d193ca7079b2e1bbddf6f8d458feb8c08ab2b8a2a"   # downloaded 2026-11-25
CSV_SHA256 = "13277ae5d8581e80b7be09d47c7d3d06fe9b8e957078f2cf6e859f955e62f996"
MISSING_CODE = -200
TARGET = "PT08.S1(CO)"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def default_csv_path() -> Path:
    return RAW_DIR / "extracted" / CSV_NAME


def load_raw(csv_path=None, check_hash: bool = True) -> pd.DataFrame:
    """Parse the raw CSV into a DataFrame indexed by timestamp; -200 becomes NaN.

    Only blank rows (no date) and the empty trailing columns are dropped; no observation
    is altered or removed.
    """
    csv_path = Path(csv_path) if csv_path is not None else default_csv_path()
    if check_hash and sha256(csv_path) != CSV_SHA256:
        raise ValueError(f"{csv_path} does not match the recorded SHA-256; re-download with "
                         "scripts/download_air_quality.py")
    df = pd.read_csv(csv_path, sep=";", decimal=",", dtype={"Date": str, "Time": str})
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df = df[df["Date"].notna() & (df["Date"].str.strip() != "")].copy()
    df["timestamp"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H.%M.%S")
    df = df.drop(columns=["Date", "Time"]).set_index("timestamp")
    num = df.columns
    df[num] = df[num].apply(pd.to_numeric, errors="raise").astype(float)
    df[num] = df[num].mask(df[num] == MISSING_CODE)
    return df


def hourly_series(df: pd.DataFrame, column: str = TARGET) -> pd.Series:
    """Return ``column`` on a complete hourly grid from the first to the last timestamp.

    Duplicate timestamps raise (none are expected); hours absent from the file appear as NaN.
    """
    if df.index.has_duplicates:
        raise ValueError("duplicate timestamps in the raw data")
    grid = pd.date_range(df.index.min(), df.index.max(), freq="h")
    return df[column].reindex(grid)


def causal_ffill(y) -> np.ndarray:
    """Forward-fill NaNs using only earlier observations (leading NaNs stay NaN)."""
    return pd.Series(np.asarray(y, dtype=float)).ffill().to_numpy()


def missing_runs(y) -> pd.DataFrame:
    """Contiguous runs of NaN: start index, end index (inclusive), length."""
    isna = np.isnan(np.asarray(y, dtype=float))
    runs, start = [], None
    for i, m in enumerate(isna):
        if m and start is None:
            start = i
        elif not m and start is not None:
            runs.append((start, i - 1, i - start)); start = None
    if start is not None:
        runs.append((start, len(isna) - 1, len(isna) - start))
    return pd.DataFrame(runs, columns=["start", "end", "length"])
