"""v0.2 holdout world: HI-Large slice (2022-08-01..08-11, splits train/val/test) followed by the holdout
(2022-08-12..10-04, split "holdout"), so every account's history runs on into the holdout.

121M rows do not fit in RAM at once, so rows are processed in hash shards:
  pass A, counterparty shards: receiver-side columns (tokens + XGBoost features), re-partitioned by account shard
  pass B, account shards: sender-side columns, tokens and features, using the same code as the in-memory path
  (ledgerfm.tokens.context_columns/tokenize, build/features.build_frame).
Output (world W):
  data/tokens/<W>/  ints/floats/label/split/txn_id/offsets .npy  (split 0 train, 1 val, 2 test, 3 holdout;
                    rows grouped by account and time-ordered inside each account; shard order between accounts)
  data/features/<W>/part_<j>.parquet  XGBoost features per account shard
Labels are carried through untouched and never summarised here.

--dry-run builds the world from the slice alone (W = aml_hi_large_dry) and requires tokens and features to equal
the existing in-memory build of data/tokens/aml_hi_large and data/features/aml_hi_large.parquet exactly.
Usage: python -u build/holdout_world.py --dry-run | --real   [--shards 16]
"""
import argparse, shutil, sys, time, pathlib
import numpy as np, polars as pl

sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "build"))
from ledgerfm.tokens import context_columns, receiver_context, tokenize
from features import build_frame, receiver_feats

SLICE = ROOT / "data/processed/aml_hi_large.parquet"
HOLD = ROOT / "data/holdout/aml_hi_large_v02.parquet"
SPLIT = {"train": 0, "val": 1, "test": 2, "holdout": 3}
SEED = 20260209


def source(real):
    s = pl.scan_parquet(SLICE)
    if not real:
        return s
    h = pl.scan_parquet(HOLD).with_columns(
        pl.lit("holdout").alias("split"), (pl.col("account").hash(seed=17) % 10).cast(pl.Int8).alias("acct_fold"))
    return pl.concat([s, h.select(s.collect_schema().names())])


def bucket(col, K):
    return (pl.col(col).hash(seed=SEED) % K).cast(pl.Int32)


def build(real, K):
    W = "aml_hi_large_ho" if real else "aml_hi_large_dry"
    tmp = ROOT / "data/interim" / f"{W}_shards"
    tok, feat = ROOT / "data/tokens" / W, ROOT / "data/features" / W
    for d in (tmp, tok, feat):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    t0 = time.time()
    # pass A: receiver side per counterparty shard, written out per account shard
    for k in range(K):
        df = source(real).filter(bucket("counterparty", K) == k).collect()
        rt = receiver_context(df)
        rf = receiver_feats(df)
        rf = rf.rename({c: f"F{c}" for c in rf.columns if c != "txn_id"})
        r = (df.select("txn_id", bucket("account", K).alias("ab")).join(rt, on="txn_id").join(rf, on="txn_id"))
        for (j,), part in r.partition_by("ab", as_dict=True).items():
            part.drop("ab").write_parquet(tmp / f"r_{k:02d}_{j:02d}.parquet")
        print(f"[A] shard {k+1}/{K}: {df.height:,} rows  ({time.time()-t0:.0f}s)", flush=True)
        del df, rt, rf, r
    # pass B: sender side, tokens and features per account shard
    n_tot = 0
    for j in range(K):
        df = source(real).filter(bucket("account", K) == j).collect()
        r = pl.read_parquet(list(tmp.glob(f"r_*_{j:02d}.parquet")))
        assert r.height == df.height, (r.height, df.height)
        rt = r.select("txn_id", "r_n_prev", "r_gap_s", "r_mean_lamt_prev", "r_cnt_24h")
        rf = r.select("txn_id", *[pl.col(c).alias(c[1:]) for c in r.columns if c.startswith("F")])
        out = build_frame(df, "aml_hi_large", rcv=rf).drop("ts").sort("txn_id")
        out.write_parquet(feat / f"part_{j:02d}.parquet", compression="zstd")
        del out, rf
        c = context_columns(df, rc=rt)
        ints, fl = tokenize(c)
        assert ints.max() < 32768 and ints.min() >= 0
        np.save(tmp / f"ints_{j:02d}.npy", ints.astype(np.int16)); np.save(tmp / f"floats_{j:02d}.npy", fl.astype(np.float16))
        np.save(tmp / f"label_{j:02d}.npy", c["label"].to_numpy().astype(np.int8))
        np.save(tmp / f"split_{j:02d}.npy", c["split"].replace_strict(SPLIT).to_numpy().astype(np.int8))
        np.save(tmp / f"txn_id_{j:02d}.npy", c["txn_id"].to_numpy())
        acc = c["account"].to_numpy()
        np.save(tmp / f"starts_{j:02d}.npy", np.flatnonzero(np.r_[True, acc[1:] != acc[:-1]]).astype(np.int64))
        n_tot += c.height
        print(f"[B] shard {j+1}/{K}: {c.height:,} rows  ({time.time()-t0:.0f}s)", flush=True)
        del df, c, ints, fl, r, rt
    # concatenate shards into one memory-mappable store
    from numpy.lib.format import open_memmap
    first = {n: np.load(tmp / f"{n}_00.npy", mmap_mode="r") for n in ("ints", "floats", "label", "split", "txn_id")}
    arrs = {n: open_memmap(tok / f"{n}.npy", "w+", a.dtype, (n_tot,) + a.shape[1:]) for n, a in first.items()}
    off, at = [], 0
    for j in range(K):
        n = len(np.load(tmp / f"label_{j:02d}.npy", mmap_mode="r"))
        for name, a in arrs.items():
            a[at:at + n] = np.load(tmp / f"{name}_{j:02d}.npy")
        off.append(np.load(tmp / f"starts_{j:02d}.npy") + at); at += n
    for a in arrs.values():
        a.flush()
    del arrs, first
    np.save(tok / "offsets.npy", np.r_[np.concatenate(off), n_tot].astype(np.int64))
    shutil.rmtree(tmp)
    print(f"[done] {W}: N={n_tot:,} accounts={sum(len(o) for o in off):,}  ({time.time()-t0:.0f}s)", flush=True)
    return W


def check_dry(W):
    """Tokens and features of the sharded build must equal the in-memory build exactly."""
    ref, new = ROOT / "data/tokens/aml_hi_large", ROOT / "data/tokens" / W
    rid, nid = np.load(ref / "txn_id.npy"), np.load(new / "txn_id.npy")
    assert len(rid) == len(nid) and len(np.unique(nid)) == len(nid), "row sets differ"
    ro, no = np.argsort(rid), np.argsort(nid)
    assert (rid[ro] == nid[no]).all(), "txn ids differ"
    for n in ("ints", "floats", "label", "split"):
        a, b = np.load(ref / f"{n}.npy")[ro], np.load(new / f"{n}.npy")[no]
        same = np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else np.array_equal(a, b)
        print(f"  tokens {n:7s} identical: {same}", flush=True); assert same, n
    # each account's rows contiguous and in the same order as in the reference
    ra = np.repeat(np.arange(len(np.load(ref / "offsets.npy")) - 1), np.diff(np.load(ref / "offsets.npy")))
    na = np.repeat(np.arange(len(np.load(new / "offsets.npy")) - 1), np.diff(np.load(new / "offsets.npy")))
    assert len(np.unique(ra)) == len(np.unique(na)), "account counts differ"
    refrow_of_new = ro[np.searchsorted(rid[ro], nid)]  # reference row holding each new row's txn_id
    ok = (np.diff(refrow_of_new)[np.diff(na) == 0] == 1).all()  # inside one account: same rows, same order
    print(f"  tokens account order identical: {ok}", flush=True); assert ok
    f_ref = pl.read_parquet(ROOT / "data/features/aml_hi_large.parquet")
    f_new = pl.read_parquet(sorted((ROOT / "data/features" / W).glob("part_*.parquet"))).sort("txn_id")
    cat = [c for c, t in f_ref.schema.items() if t == pl.Categorical]
    f_ref = f_ref.with_columns(pl.col(cat).cast(pl.String)); f_new = f_new.with_columns(pl.col(cat).cast(pl.String))
    assert f_ref.columns == f_new.columns, (f_ref.columns, f_new.columns)
    same = f_ref.equals(f_new, null_equal=True)
    print(f"  features identical: {same}", flush=True); assert same
    print("[dry-run] PASS: sharded build == in-memory build", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true"); g.add_argument("--real", action="store_true")
    ap.add_argument("--shards", type=int, default=16)
    a = ap.parse_args()
    W = build(a.real, a.shards)
    if a.dry_run:
        check_dry(W)
