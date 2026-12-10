"""B4/B5: merged ledgers. One sequence holds the money that went OUT of an account and the money that came IN.

  --by account  (B4) key = the account: its sent rows (sender-view tokens) + received rows (receiver-view tokens, <ds>__in)
  --by owner    (B5) key = the owner from accounts.csv: all sent and received rows of all the owner's accounts

Rows keep their v0.1 tokens, so the tokenizer is unchanged. Two columns are added:
  ints[:, -1]   direction: 1 sent, 2 received
  floats[:, -1] log1p(seconds since the previous row of the merged sequence) / 15  (0 for the first row)
Order inside a key: time, split, then sent before received at equal timestamps (a received row at the same minute is
never shown before the sent row it might explain), then txn_id.
Only sent rows are scored or trained on (score.npy); received rows are context and carry label 0, txn_id -(id+1).
Output: data/tokens/<ds>__mrg (account) or <ds>__own (owner).
Usage: python -u build/merge_ledger.py --by account|owner ds [ds ...]
"""
import sys, time, pathlib
import numpy as np, polars as pl

sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "build"))
TOK, PROC = ROOT / "data/tokens", ROOT / "data/processed"


def view(ds, suffix, keycol):
    d = TOK / f"{ds}{suffix}"
    tid = np.load(d / "txn_id.npy")
    p = pl.scan_parquet(PROC / f"{ds}.parquet").select("txn_id", "ts", pl.col(keycol).alias("key")).collect()
    f = pl.DataFrame({"txn_id": tid, "row": np.arange(len(tid), dtype=np.int64)}).join(p, on="txn_id", how="left", maintain_order="left")
    assert f["ts"].null_count() == 0
    return d, f


def build(ds, by):
    t0 = time.time()
    out_name = f"{ds}__{'mrg' if by == 'account' else 'own'}"
    dst = TOK / out_name
    if (dst / "offsets.npy").exists():
        print(f"[skip] {out_name}", flush=True); return
    d_out, fo = view(ds, "", "account")
    d_in, fi = view(ds, "__in", "counterparty")
    fo = fo.with_columns(pl.lit(0, pl.Int8).alias("src"), pl.Series("sp", np.load(d_out / "split.npy")))
    fi = fi.with_columns(pl.lit(1, pl.Int8).alias("src"), pl.Series("sp", np.load(d_in / "split.npy")))
    f = pl.concat([fo, fi])
    if by == "owner":
        import entity_feats as ef
        own = ef.owners(ds)
        f = (f.with_columns(ef.norm("key").alias("k")).join(own, on="k", how="left", maintain_order="left")
             .with_columns(pl.col("owner").fill_null(pl.col("k")).alias("key")).drop("k", "owner"))
    f = f.with_columns(pl.col("key").cast(pl.Categorical).to_physical().alias("key"))
    f = f.sort("key", "ts", "sp", "src", "txn_id")  # sp: the split boundary minute holds rows of two splits
    src = f["src"].to_numpy().astype(bool); row = f["row"].to_numpy(); N = len(row)
    key = f["key"].to_numpy(); ts = f["ts"].dt.epoch("s").to_numpy()
    first = np.r_[True, key[1:] != key[:-1]]
    gap = np.where(first, 0.0, np.r_[0, np.diff(ts)].astype(np.float64))
    del f
    dst.mkdir(parents=True, exist_ok=True)
    for name, extra in (("ints", None), ("floats", None)):
        a_o = np.load(d_out / f"{name}.npy", mmap_mode="r"); a_i = np.load(d_in / f"{name}.npy", mmap_mode="r")
        m = np.empty((N, a_o.shape[1] + 1), a_o.dtype)
        io, ii = np.flatnonzero(~src), np.flatnonzero(src)
        m[io, :-1] = a_o[row[io]]; m[ii, :-1] = a_i[row[ii]]
        m[:, -1] = np.where(src, 2, 1) if name == "ints" else (np.log1p(np.clip(gap, 0, None)) / 15).astype(m.dtype)
        np.save(dst / f"{name}.npy", m); del m
    lab = np.load(d_out / "label.npy"); sp_o = np.load(d_out / "split.npy"); sp_i = np.load(d_in / "split.npy")
    tid_o = np.load(d_out / "txn_id.npy"); tid_i = np.load(d_in / "txn_id.npy")
    np.save(dst / "label.npy", np.where(src, 0, lab[np.where(src, 0, row)]).astype(np.int8))
    np.save(dst / "split.npy", np.where(src, sp_i[np.where(src, row, 0)], sp_o[np.where(src, 0, row)]).astype(np.int8))
    np.save(dst / "txn_id.npy", np.where(src, -(tid_i[np.where(src, row, 0)] + 1), tid_o[np.where(src, 0, row)]))
    np.save(dst / "score.npy", (~src).astype(np.int8))
    starts = np.flatnonzero(first)
    np.save(dst / "offsets.npy", np.r_[starts, N].astype(np.int64))
    # checks: every sent row exactly once and scored; split never goes back in time inside a key
    sp = np.load(dst / "split.npy"); assert (np.diff(sp)[~first[1:]] >= 0).all(), "split not time-monotone in a key"
    assert (~src).sum() == len(tid_o) and src.sum() == len(tid_i)
    lens = np.diff(np.r_[starts, N])
    print(f"[mrg ] {out_name}: N={N:,} keys={len(starts):,} len p50={np.median(lens):.0f} p90={np.percentile(lens, 90):.0f} "
          f"max={lens.max():,}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    by = a[a.index("--by") + 1]; assert by in ("account", "owner")
    for ds in [x for i, x in enumerate(a) if not x.startswith("--") and a[i - 1] != "--by"]:
        build(ds, by)
