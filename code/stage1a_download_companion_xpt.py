#!/usr/bin/env python3
"""Stage 1a — download companion official CDC NHANES XPT files required for the full analysis.

Adds (i) cardiometabolic / questionnaire files for 2017-March 2020 (P_*) and 2021-2023 (*_L) cycles,
and (ii) the 1999-2016 demographic, laboratory and examination files that pair with the already-downloaded
NCHS public-use linked mortality files. Every file is recorded with URL, bytes, SHA-256 and row count.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "_WORK/01_raw_data"
PRI = RAW / "primary"
POST = RAW / "validation/nhanes_2021_2023"
HIST = RAW / "validation/nhanes_1999_2016"
HIST.mkdir(parents=True, exist_ok=True)
BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research pipeline)"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if data[:6] != b"HEADER":
                raise ValueError("not an XPT payload")
            return data
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def main() -> None:
    jobs: list[tuple[str, str, Path, str]] = []
    for nm in ["P_DIQ", "P_BPXO", "P_BPQ", "P_HDL", "P_TRIGLY", "P_GLU", "P_MCQ"]:
        jobs.append((nm, "2017", PRI, "NHANES 2017-March 2020 companion"))
    for nm in ["BPXO_L", "BPQ_L", "MCQ_L"]:
        jobs.append((nm, "2021", POST, "NHANES Aug 2021-Aug 2023 companion"))
    suffix = {1999: "", 2001: "_B", 2003: "_C", 2005: "_D", 2007: "_E", 2009: "_F", 2011: "_G", 2013: "_H", 2015: "_I"}
    for yr, sx in suffix.items():
        early = yr <= 2003
        names = [f"DEMO{sx}", f"BMX{sx}", f"DIQ{sx}", f"ALQ{sx}", f"SMQ{sx}"]
        if early:
            pre = {1999: ("LAB18", "LAB25", "LAB10", "LAB02"), 2001: ("L40_B", "L25_B", "L10_B", "L02_B"), 2003: ("L40_C", "L25_C", "L10_C", "L02_C")}[yr]
            names += list(pre)
        else:
            names += [f"BIOPRO{sx}", f"CBC{sx}", f"GHB{sx}", f"HEPBD{sx}", f"HEPC{sx}"]
        for nm in names:
            jobs.append((nm, str(yr), HIST, f"NHANES {yr}-{yr+1} mortality-linked companion"))

    manifest = []
    for nm, yr, outdir, role in jobs:
        url = BASE.format(year=yr, name=nm)
        out = outdir / f"{nm}.xpt"
        status = "ok"
        try:
            if not out.exists():
                out.write_bytes(fetch(url))
                time.sleep(0.3)
            n = len(pd.read_sas(out, format="xport"))
        except Exception as exc:  # record honestly, never fabricate
            status, n = f"failed: {exc}", None
        rec = {"relative_path": str(out.relative_to(RAW)) if out.exists() else None, "url": url, "role": role,
               "status": status, "records": n,
               "bytes": out.stat().st_size if out.exists() else None,
               "sha256": sha256(out) if out.exists() else None,
               "downloaded_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        manifest.append(rec)
        print(f"{status:8s} {nm:10s} {yr} rows={n}")
    (RAW / "DATA_MANIFEST_STAGE1.json").write_text(json.dumps({"files": manifest}, indent=2), encoding="utf-8")
    bad = [m for m in manifest if m["status"] != "ok"]
    print(f"done: {len(manifest) - len(bad)} ok, {len(bad)} failed")


if __name__ == "__main__":
    main()
