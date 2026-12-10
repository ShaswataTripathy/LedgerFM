"""B6: shared-entity features on IEEE-CIS (evaluation only; Kaggle rules keep it out of any weights).

An entity is something several accounts can share: device (DeviceInfo + id_30 + id_31), card (card1-card6),
address (addr1 + addr2), payer email domain, recipient email domain. Account = the reconstructed uid.
Per entity, strict past (ts < t): distinct accounts seen with it (1/7/30 d), its transactions (1/7 d), and how
many distinct entities of that type the account itself used (7 d). Missing entity -> features null.
Output: data/features/ieee_cis__ent.parquet; coverage printed and saved to results/ieee_entity_coverage.json
"""
import sys, json, time, pathlib
import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "build"))
from entity_feats import window_sum, window_distinct, D

ENT = {
    "dev": ["DeviceInfo", "id_30", "id_31"], "card": ["card1", "card2", "card3", "card4", "card5", "card6"],
    "addr": ["addr1", "addr2"], "pem": ["P_emaildomain"], "rem": ["R_emaildomain"],
}


def main():
    t0 = time.time()
    p = pl.read_parquet(ROOT / "data/processed/ieee_cis.parquet", columns=["txn_id", "ts", "account"])
    raw = pl.read_parquet(ROOT / "data/interim/ieee_cis.raw.parquet", columns=["txn_id"] + sum(ENT.values(), []))
    df = p.join(raw.with_columns(pl.col("txn_id").cast(pl.Int64)), on="txn_id", how="left").with_columns(
        pl.col("ts").dt.epoch("us").alias("t"), pl.col("account").cast(pl.Categorical).to_physical().cast(pl.Int64).alias("acc"))
    cov = {}
    for e, cols in ENT.items():
        # entity present only if its first (main) column is present
        k = pl.when(pl.col(cols[0]).is_not_null()).then(pl.concat_str([pl.col(c).cast(pl.String).fill_null("na") for c in cols], separator="|"))
        df = df.with_columns(k.alias(e))
        cov[e] = round(1 - df[e].null_count() / df.height, 4)
        df = df.with_columns(pl.col(e).cast(pl.Categorical).to_physical().cast(pl.Int64).alias(e + "_i"))
    df = df.sort("t")
    cols = [df.select("txn_id")]
    for e in ENT:
        has = df[e].is_not_null()
        src = df.filter(has).select(pl.col(e + "_i").alias("key"), pl.col("acc").alias("other"), "t")
        q = df.select(pl.col(e + "_i").fill_null(-1).alias("key"), "t")
        fs = [window_distinct(src, q, w, f"e_{e}_dacc_{n}") for w, n in ((D, "1d"), (7 * D, "7d"), (30 * D, "30d"))]
        fs += [window_sum(src, q, w, f"e_{e}_cnt_{n}") for w, n in ((D, "1d"), (7 * D, "7d"))]
        srca = df.filter(has).select(pl.col("acc").alias("key"), pl.col(e + "_i").alias("other"), "t")
        fs.append(window_distinct(srca, df.select(pl.col("acc").alias("key"), "t"), 7 * D, f"e_acc_d{e}_7d"))
        f = pl.concat(fs, how="horizontal")
        f = f.with_columns([pl.when(has).then(pl.col(c)).cast(pl.Float32).alias(c) for c in f.columns if not c.startswith("e_acc_")])
        cols.append(f)
        print(f"  {e}: coverage {cov[e]:.3f} ({time.time()-t0:.0f}s)", flush=True)
    out = pl.concat(cols, how="horizontal").sort("txn_id")
    out.write_parquet(ROOT / "data/features/ieee_cis__ent.parquet", compression="zstd")
    json.dump(cov, open(ROOT / "results/ieee_entity_coverage.json", "w"), indent=1)
    print(f"[ent] ieee_cis {out.shape} coverage {cov}", flush=True)


if __name__ == "__main__":
    main()
