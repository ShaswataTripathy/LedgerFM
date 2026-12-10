"""B3: multi-account (entity) features for XGBoost, a diagnostic for Kevin Carter's mule / account-farm question.

Strict past only: a row at time t sees transactions with ts < t (equal timestamps are NOT past).
Counts are exact: each past transaction (or pair) is an interval event, read back with a strict as-of join.

  receiver R (counterparty): distinct senders into R, first-time senders into R (1/7/30 d), R's own outflow (7 d)
  sender A (account):        money into A (count, log-sum, 1/7 d), distinct senders into A (= two-hop fan-in of R),
                             seconds since A last received, pass-through (this amount / amount received in 1 d),
                             distinct recipients of A (7 d)
  owner (accounts.csv):      the same counted over all accounts of A's owner and of R's owner, accounts per owner,
                             same-owner flag
Output: data/features/<ds>__ent.parquet (txn_id + e_* columns). Join on txn_id.
Usage: python -u build/entity_feats.py [ds ...]
"""
import sys, time, pathlib
import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC, FEAT, META = ROOT / "data/processed", ROOT / "data/features", ROOT / "data/raw/aml_meta"
STEM = {"aml_hi_small": "HI-Small", "aml_li_small": "LI-Small", "aml_hi_medium": "HI-Medium",
        "aml_li_medium": "LI-Medium", "aml_hi_large": "HI-Large"}  # accounts.csv only; never the HI-Large pattern file
D = 86_400_000_000  # one day in microseconds
INF = 2**62


def norm(col):
    """'0010057_803A115E0' and bank '10057' -> one key."""
    p = pl.col(col).str.split("_")
    return p.list.get(0).cast(pl.Int64).cast(pl.String) + "_" + p.list.get(1)


def owners(ds):
    a = pl.read_csv(META / f"{STEM[ds]}_accounts.csv", schema_overrides={"Bank ID": pl.String, "Account Number": pl.String},
                    columns=["Bank ID", "Account Number", "Entity ID"])
    return a.select((pl.col("Bank ID").cast(pl.Int64).cast(pl.String) + "_" + pl.col("Account Number")).alias("k"),
                    pl.col("Entity ID").alias("owner")).unique("k")


def read_back(ev, q, name):
    """ev: (key, t, d) interval edges; value at query (key, t) = sum of d over edges with time < t."""
    cum = (ev.group_by("key", "t").agg(pl.col("d").sum()).sort("key", "t")
           .with_columns(pl.col("d").cum_sum().over("key").alias(name)).drop("d").sort("t"))
    r = q.join_asof(cum, on="t", by="key", strategy="backward", allow_exact_matches=False)
    return r.select(pl.col(name).fill_null(0))


def window_sum(src, q, w, name, weight=None):
    """sum of weight over src rows (key, t) with t-w <= ts < t."""
    wt = pl.lit(1, pl.Int64) if weight is None else pl.col(weight)
    ev = pl.concat([src.select("key", "t", wt.alias("d")), src.select("key", (pl.col("t") + w).alias("t"), (-wt).alias("d"))])
    return read_back(ev, q, name)


def window_distinct(src, q, w, name):
    """number of distinct `other` with a src row (key, other, ts) and t-w <= ts < t."""
    p = (src.select("key", "other", "t").unique().sort("key", "other", "t")
         .with_columns(pl.col("t").shift(-1).over("key", "other").fill_null(INF).alias("nx")))
    end = pl.min_horizontal(pl.col("nx"), pl.col("t") + w)
    ev = pl.concat([p.select("key", "t", pl.lit(1, pl.Int64).alias("d")), p.select("key", end.alias("t"), pl.lit(-1, pl.Int64).alias("d"))])
    return read_back(ev, q, name)


def window_new(src, q, w, name):
    """number of first-ever (key, other) rows with t-w <= ts < t."""
    first = src.group_by("key", "other").agg(pl.col("t").min())
    return window_sum(first, q, w, name)


def last_before(src, q, name):
    """seconds since the latest src row of key strictly before t (null if none)."""
    s = src.select("key", "t").unique().sort("t").with_columns(pl.col("t").alias("_lt"))
    r = q.join_asof(s, on="t", by="key", strategy="backward", allow_exact_matches=False)
    return r.select(((pl.col("t") - pl.col("_lt")) / 1e6).alias(name))


def build(ds):
    t0 = time.time()
    df = pl.read_parquet(PROC / f"{ds}.parquet", columns=["txn_id", "ts", "account", "counterparty", "amount"])
    own = owners(ds)
    # integer ids for accounts and owners (string keys would double the memory)
    df = df.with_columns(norm("account").alias("a"), norm("counterparty").alias("c"))
    df = df.join(own.rename({"k": "a", "owner": "oa"}), on="a", how="left").join(own.rename({"k": "c", "owner": "oc"}), on="c", how="left")
    miss = df["oa"].null_count() + df["oc"].null_count()
    df = df.with_columns(pl.col("oa").fill_null(pl.col("a")), pl.col("oc").fill_null(pl.col("c")))  # no owner -> own owner
    nacct = own.group_by("owner").agg(pl.len().alias("n"))
    ids = pl.concat([df["a"], df["c"], df["oa"], df["oc"]]).unique().to_frame("s").with_row_index("i")
    m = dict(zip(ids["s"].to_list(), ids["i"].to_list()))
    df = df.with_columns(
        pl.col("ts").dt.epoch("us").alias("t"), pl.col("amount").abs().alias("amt"),
        *[pl.col(k).replace_strict(m, return_dtype=pl.UInt32).alias(k + "_i") for k in ("a", "c", "oa", "oc")],
        pl.col("oa").replace_strict(dict(zip(nacct["owner"], nacct["n"])), default=1, return_dtype=pl.Int32).alias("e_o_nacct"),
        pl.col("oc").replace_strict(dict(zip(nacct["owner"], nacct["n"])), default=1, return_dtype=pl.Int32).alias("e_ro_nacct"),
        (pl.col("oa") == pl.col("oc")).cast(pl.Int8).alias("e_same_owner"),
    ).select("txn_id", "t", "amt", "a_i", "c_i", "oa_i", "oc_i", "e_o_nacct", "e_ro_nacct", "e_same_owner").sort("t")
    print(f"[ent] {ds}: {df.height:,} rows, {miss} rows without owner, ids in {time.time()-t0:.0f}s", flush=True)
    lamt = pl.col("amt").log1p()
    # sources: transactions seen from each key's point of view
    into = lambda k, o: df.select(pl.col(k).alias("key"), pl.col(o).alias("other"), "t", lamt.alias("la"), "amt")
    in_c = into("c_i", "a_i")      # money into an account, other = sender
    out_a = into("a_i", "c_i")     # money out of an account, other = recipient
    in_o = into("oc_i", "a_i")     # money into any account of an owner
    out_o = into("oa_i", "c_i")    # money out of any account of an owner
    qa = df.select(pl.col("a_i").alias("key"), "t")
    qc = df.select(pl.col("c_i").alias("key"), "t")
    qo = df.select(pl.col("oa_i").alias("key"), "t")
    qr = df.select(pl.col("oc_i").alias("key"), "t")
    cols = []

    def add(s):
        cols.append(s)
        print(f"  {s.columns[0]:<18} {time.time()-t0:6.0f}s", flush=True)

    for w, wn in ((D, "1d"), (7 * D, "7d"), (30 * D, "30d")):
        add(window_distinct(in_c, qc, w, f"e_r_dsnd_{wn}"))
        add(window_new(in_c, qc, w, f"e_r_newsnd_{wn}"))
    add(window_sum(out_a.rename({"key": "key"}), qc, 7 * D, "e_r_out_cnt_7d"))
    add(window_distinct(out_a, qc, 7 * D, "e_r_dout_7d"))
    for w, wn in ((D, "1d"), (7 * D, "7d")):
        add(window_sum(in_c, qa, w, f"e_s_in_cnt_{wn}"))
        add(window_sum(in_c, qa, w, f"e_s_in_lsum_{wn}", "la"))
    add(window_sum(in_c, qa, D, "_in_amt_1d", "amt"))
    add(window_distinct(in_c, qa, 7 * D, "e_s_dsnd_7d"))
    add(window_distinct(out_a, qa, 7 * D, "e_s_dout_7d"))
    add(last_before(in_c, qa, "e_s_since_in_s"))
    for w, wn in ((D, "1d"), (7 * D, "7d")):
        add(window_sum(out_o, qo, w, f"e_o_out_cnt_{wn}"))
        add(window_sum(in_o, qo, w, f"e_o_in_cnt_{wn}"))
    add(window_distinct(out_o, qo, 7 * D, "e_o_dout_7d"))
    add(window_distinct(in_o, qo, 7 * D, "e_o_dsnd_7d"))
    add(window_sum(in_o, qr, 7 * D, "e_ro_in_cnt_7d"))
    add(window_distinct(in_o, qr, 7 * D, "e_ro_dsnd_7d"))
    add(window_new(in_o, qr, 7 * D, "e_ro_newsnd_7d"))
    out = pl.concat([df.select("txn_id", "amt", "e_o_nacct", "e_ro_nacct", "e_same_owner"), *cols], how="horizontal")
    out = out.with_columns(
        pl.when(pl.col("_in_amt_1d") > 0).then(pl.col("amt") / pl.col("_in_amt_1d")).alias("e_s_pass_1d"),
        *[pl.col(c).cast(pl.Float32) for c in out.columns if c.startswith("e_") and c not in ("e_same_owner",)],
    ).drop("amt", "_in_amt_1d").sort("txn_id")
    out.write_parquet(FEAT / f"{ds}__ent.parquet", compression="zstd")
    print(f"[ent] {ds}: {out.shape} in {time.time()-t0:.0f}s", flush=True)


def selftest():
    """Brute-force check of the interval logic on a tiny random ledger."""
    import random
    random.seed(0)
    rows = [(random.randrange(4), random.randrange(5), random.randrange(40) * D // 4) for _ in range(300)]
    src = pl.DataFrame(rows, schema=["key", "other", "t"], orient="row").with_columns(pl.col("t").cast(pl.Int64))
    q = src.select("key", "t").sort("t")
    w = 3 * D
    a = window_distinct(src, q, w, "x")["x"].to_list()
    b = window_new(src, q, w, "y")["y"].to_list()
    c = window_sum(src.with_columns(pl.lit(1, pl.Int64).alias("one")), q, w, "z")["z"].to_list()
    first = {}
    for k, o, t in sorted(rows, key=lambda r: r[2]):
        first.setdefault((k, o), t)
    for (k, t), x, y, z in zip(q.iter_rows(), a, b, c):
        past = [(kk, o, tt) for kk, o, tt in rows if kk == k and t - w <= tt < t]
        assert x == len({o for _, o, _ in past}), ("distinct", k, t)
        assert y == sum(1 for (kk, o), tt in first.items() if kk == k and t - w <= tt < t), ("new", k, t)
        assert z == len(past), ("count", k, t)
    print("selftest ok", flush=True)


if __name__ == "__main__":
    selftest()
    for n in sys.argv[1:] or ["aml_hi_small", "aml_li_small", "aml_hi_medium", "aml_li_medium", "aml_hi_large"]:
        build(n)
