"""v0.2 HOLDOUT: IBM AML HI-Large rows dated 2022-08-12 .. 2022-10-04 (54 complete days).

Never used for training or model selection in v0.1. Do not look at its labels before v0.2 choices are frozen.
Only complete lines are read. The partial file ends at 2022-10-05 05:25; rows dated after 10-04 are
incomplete (per-day counts drop from ~1.9M to <500k), so they are dropped.
Output: data/holdout/aml_hi_large_v02.parquet (canonical schema, no split column yet)
"""
import sys, time, pathlib, datetime as dt
import polars as pl

sys.stdout.reconfigure(encoding="utf-8"); pl.Config.set_ascii_tables(True); pl.Config.set_tbl_rows(80)
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "build"))
import convert

START, END = dt.datetime(2022, 8, 12), dt.datetime(2022, 10, 5)
COMPLETE_ROWS = 121_654_583  # newlines in the partial file minus the header line (counted 2026-11-20)

if __name__ == "__main__":
    t0 = time.time()
    lf, _, _ = convert.aml("aml_hi_large")
    lf = lf.head(COMPLETE_ROWS).filter((pl.col("ts") >= START) & (pl.col("ts") < END))
    out = ROOT / "data/holdout"; out.mkdir(parents=True, exist_ok=True)
    tmp = out / "aml_hi_large_v02.tmp.parquet"
    lf.select([pl.col(c).cast(t) for c, t in convert.CANON.items()]).sink_parquet(tmp, compression="zstd")
    days = pl.scan_parquet(tmp).group_by(pl.col("ts").dt.date().alias("day")).agg(pl.len()).sort("day").collect()
    print(days, flush=True)
    df = pl.scan_parquet(tmp).sort("account", "ts", "txn_id")
    df.sink_parquet(out / "aml_hi_large_v02.parquet", compression="zstd", row_group_size=1_000_000)
    tmp.unlink()
    n = pl.scan_parquet(out / "aml_hi_large_v02.parquet").select(pl.len().alias("n"), pl.col("ts").min().alias("t0"), pl.col("ts").max().alias("t1")).collect()
    print(f"holdout {n.row(0)}  {time.time()-t0:.0f}s", flush=True)
