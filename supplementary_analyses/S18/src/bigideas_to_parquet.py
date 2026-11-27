"""Phase 0: stream BIG IDEAs raw CSVs into 1-minute summary Parquet files (CPU/RAM friendly).

Per subject (data/raw/.../<sid>/):
  ACC (32 Hz, units 1/64 g)  -> per minute: mean x/y/z, mean & std of magnitude (g), mean ENMO (g), n
  BVP (64 Hz), EDA (4 Hz), TEMP (4 Hz) -> per minute: mean, std, min, max, n
  HR  (1 Hz, minute-resolution timestamps) -> per minute: mean, std, min, max, n
  IBI (beat-to-beat)          -> per minute: n beats, mean IBI, RMSSD of successive diffs
  Dexcom -> EGV rows only (timestamp, glucose mg/dL, raw text for Low/High)
  Food_Log -> as is, with parsed timestamps
Outputs: data/interim/bigideas/<sid>/*.parquet and data/interim/bigideas/manifest.json
(rows read per file, rows aggregated, bad rows, seconds) so that deletion of raw CSVs can be checked.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "big-ideas-glycemic-wearable_1.1.3" / "extracted" / \
    "big-ideas-lab-glycemic-variability-and-wearable-device-data-1.1.3"
OUT = ROOT / "data" / "interim" / "bigideas"

BLOCK = 64 << 20  # 64 MB CSV blocks


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def stream_minutes(path: Path, cols: list[str], derive) -> tuple[pd.DataFrame, dict]:
    """Stream a high-rate CSV and return per-minute partial aggregates combined."""
    names = ["datetime", *cols]
    bad = {"n": 0}

    def on_bad(_row):
        bad["n"] += 1
        return "skip"

    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=BLOCK, skip_rows=1, column_names=names),
        parse_options=pacsv.ParseOptions(invalid_row_handler=on_bad),
        convert_options=pacsv.ConvertOptions(
            column_types={"datetime": pa.timestamp("us"), **{c: pa.float64() for c in cols}}),
    )
    parts, n_rows = [], 0
    for batch in reader:
        n_rows += batch.num_rows
        tbl = pa.Table.from_batches([batch])
        minute = pc.floor_temporal(tbl["datetime"], 1, "minute")
        feats = derive(tbl)  # dict name -> array
        t = pa.table({"minute": minute, **feats})
        aggs = []
        for name in feats:
            sq = pc.multiply(t[name], t[name])
            t = t.append_column(f"{name}__sq", sq)
            aggs += [(name, "sum"), (name, "count"), (name, "min"), (name, "max"), (f"{name}__sq", "sum")]
        parts.append(t.group_by("minute").aggregate(aggs).to_pandas())
    df = pd.concat(parts, ignore_index=True)
    agg = {c: ("min" if c.endswith("_min") else "max" if c.endswith("_max") else "sum")
           for c in df.columns if c != "minute"}
    df = df.groupby("minute", sort=True).agg(agg).reset_index()
    out = pd.DataFrame({"minute": df["minute"]})
    n_agg = 0
    for name in [c[:-4] for c in df.columns if c.endswith("_sum") and not c.endswith("__sq_sum")]:
        n = df[f"{name}_count"]
        mean = df[f"{name}_sum"] / n
        var = (df[f"{name}__sq_sum"] / n - mean ** 2).clip(lower=0) * n / (n - 1).where(n > 1)
        out[f"{name}_mean"] = mean
        out[f"{name}_std"] = np.sqrt(var)
        out[f"{name}_min"] = df[f"{name}_min"]
        out[f"{name}_max"] = df[f"{name}_max"]
        out[f"{name}_n"] = n.astype("int32")
        n_agg = int(n.sum())
    return out, {"rows_read": n_rows, "rows_aggregated": n_agg, "bad_rows": bad["n"]}


def derive_acc(t: pa.Table) -> dict:
    x, y, z = (pc.divide(t[c], 64.0) for c in ("acc_x", "acc_y", "acc_z"))
    mag = pc.sqrt(pc.add(pc.add(pc.multiply(x, x), pc.multiply(y, y)), pc.multiply(z, z)))
    enmo = pc.max_element_wise(pc.subtract(mag, 1.0), 0.0)
    return {"acc_x": x, "acc_y": y, "acc_z": z, "acc_mag": mag, "acc_enmo": enmo}


def single(col: str):
    return lambda t: {col: t[col]}


def do_hr(path: Path) -> tuple[pd.DataFrame, dict]:
    d = pd.read_csv(path, skipinitialspace=True)
    d.columns = ["datetime", "hr"]
    # Timestamp format differs between subjects: "2/13/20 15:29" (US, minute resolution) or ISO 8601.
    fmt = "ISO8601" if str(d["datetime"].iloc[0])[:4].isdigit() else "%m/%d/%y %H:%M"
    d["minute"] = pd.to_datetime(d["datetime"], format=fmt).dt.floor("min")
    g = d.groupby("minute")["hr"].agg(["mean", "std", "min", "max", "count"]).reset_index()
    g.columns = ["minute", "hr_mean", "hr_std", "hr_min", "hr_max", "hr_n"]
    return g, {"rows_read": len(d), "rows_aggregated": int(g["hr_n"].sum()), "bad_rows": 0}


def do_ibi(path: Path) -> tuple[pd.DataFrame, dict]:
    d = pd.read_csv(path, skipinitialspace=True)
    d.columns = ["datetime", "ibi"]
    d["datetime"] = pd.to_datetime(d["datetime"], format="ISO8601")
    d = d.sort_values("datetime")
    d["minute"] = d["datetime"].dt.floor("min")
    d["sd2"] = d["ibi"].diff() ** 2
    d.loc[d["minute"] != d["minute"].shift(), "sd2"] = np.nan  # successive diffs within the minute only
    g = d.groupby("minute").agg(ibi_n=("ibi", "count"), ibi_mean=("ibi", "mean"),
                                ibi_rmssd=("sd2", lambda s: np.sqrt(s.mean()))).reset_index()
    return g, {"rows_read": len(d), "rows_aggregated": int(g["ibi_n"].sum()), "bad_rows": 0}


def do_dexcom(path: Path) -> tuple[pd.DataFrame, dict]:
    d = pd.read_csv(path)
    ts_col = [c for c in d.columns if c.startswith("Timestamp")][0]
    egv = d[d["Event Type"] == "EGV"].copy()
    raw = egv["Glucose Value (mg/dL)"].astype(str)
    out = pd.DataFrame({
        "timestamp": pd.to_datetime(egv[ts_col], format="ISO8601"),
        "glucose": pd.to_numeric(raw, errors="coerce"),
        "glucose_raw": raw,
        "rate_of_change": pd.to_numeric(egv["Glucose Rate of Change (mg/dL/min)"], errors="coerce"),
    }).sort_values("timestamp").reset_index(drop=True)
    return out, {"rows_read": len(d), "rows_egv": len(out), "bad_rows": 0}


FOOD_COLS = ["date", "time", "time_begin", "time_end", "logged_food", "amount", "unit", "searched_food",
             "calorie", "total_carb", "dietary_fiber", "sugar", "protein", "total_fat"]
# Subject 003 file has no header and 11 columns. Column meaning INFERRED from values
# (e.g. gumdrops: 130 kcal, 33 g carb, 21 g sugar, 0 g protein): no time_end, fiber or fat columns.
FOOD_COLS_NOHEADER_11 = ["date", "time", "time_begin", "logged_food", "amount", "unit", "searched_food",
                         "calorie", "total_carb", "sugar", "protein"]


def do_food(path: Path) -> tuple[pd.DataFrame, dict]:
    first = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()[0]
    info = {"bad_rows": 0}
    if first.lower().startswith("date"):
        d = pd.read_csv(path)
        d = d.rename(columns={"time_of_day": "time"})
    else:
        d = pd.read_csv(path, header=None)
        if d.shape[1] != len(FOOD_COLS_NOHEADER_11):
            raise ValueError(f"unexpected headerless food log with {d.shape[1]} columns: {path}")
        d.columns = FOOD_COLS_NOHEADER_11
        info["note"] = "no header; columns inferred (calorie,total_carb,sugar,protein); fiber/fat/time_end absent"
    for c in FOOD_COLS:
        if c not in d:
            d[c] = np.nan
    d = d[FOOD_COLS]
    d["time_begin"] = pd.to_datetime(d["time_begin"], errors="coerce")
    d["time_end"] = d["time_end"].astype("string")  # mixed formats (time only / datetime); kept raw
    info["rows_read"] = len(d)
    info["time_begin_unparsed"] = int(d["time_begin"].isna().sum())
    return d, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*", help="subject ids like 001 (default: all)")
    ap.add_argument("--signals", nargs="*", help="subset of signals, e.g. Food_Log Dexcom (default: all)")
    args = ap.parse_args()
    subjects = args.subjects or sorted(p.name for p in RAW.iterdir() if p.is_dir() and p.name.isdigit())
    mpath = OUT / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {}
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {
        "ACC": lambda p: stream_minutes(p, ["acc_x", "acc_y", "acc_z"], derive_acc),
        "BVP": lambda p: stream_minutes(p, ["bvp"], single("bvp")),
        "EDA": lambda p: stream_minutes(p, ["eda"], single("eda")),
        "TEMP": lambda p: stream_minutes(p, ["temp"], single("temp")),
        "HR": do_hr, "IBI": do_ibi, "Dexcom": do_dexcom, "Food_Log": do_food,
    }
    if args.signals:
        jobs = {k: v for k, v in jobs.items() if k in args.signals}
    for sid in subjects:
        sdir = OUT / sid
        sdir.mkdir(exist_ok=True)
        manifest.setdefault(sid, {})
        for sig, fn in jobs.items():
            src = RAW / sid / f"{sig}_{sid}.csv"
            if not src.exists():
                manifest[sid][sig] = {"missing": True}
                log(f"{sid} {sig}: missing")
                continue
            t0, c0 = time.time(), time.process_time()
            df, info = fn(src)
            dst = sdir / f"{sig.lower()}{'_1min' if sig not in ('Dexcom', 'Food_Log') else ''}.parquet"
            df.to_parquet(dst, index=False)
            info.update(src_bytes=src.stat().st_size, out_rows=len(df), out_file=dst.name,
                        wall_s=round(time.time() - t0, 1), cpu_s=round(time.process_time() - c0, 1))
            manifest[sid][sig] = info
            mpath.write_text(json.dumps(manifest, indent=1))
            log(f"{sid} {sig}: {json.dumps(info)}")
    log("done")


if __name__ == "__main__":
    main()
