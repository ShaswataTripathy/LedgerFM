"""Recall per laundering pattern on the VALIDATION split, from cached v0.1 scores. No test or holdout rows are used.

Pattern rows come from IBM's *_Patterns.txt (Small/Medium only: HI-Large's file would reveal holdout labels).
Threshold per model: the score that 0.1% (and 1%) of legitimate validation rows exceed.
Output: results/pattern_val_v01.jsonl
"""
import json, pathlib, re
import numpy as np, polars as pl

ROOT = pathlib.Path(__file__).resolve().parents[1]
SETS = {"aml_hi_small": "HI-Small", "aml_li_small": "LI-Small", "aml_hi_medium": "HI-Medium", "aml_li_medium": "LI-Medium"}
KEY = ["ts", "account", "counterparty", "amount", "amount_recv", "currency", "currency_recv", "channel"]


def patterns(f):
    rows, typ = [], None
    for ln in open(f, encoding="utf-8"):
        ln = ln.strip()
        if ln.startswith("BEGIN"):
            typ = re.match(r"BEGIN LAUNDERING ATTEMPT - ([A-Z-]+)", ln).group(1).strip("-")
        elif ln and not ln.startswith("END"):
            v = ln.split(",")
            rows.append((v[0], f"{v[1]}_{v[2]}", f"{v[3]}_{v[4]}", float(v[7]), float(v[5]), v[8], v[6], v[9], typ))
    d = pl.DataFrame(rows, schema=KEY + ["pattern"], orient="row")
    return d.with_columns(pl.col("ts").str.strptime(pl.Datetime("us"), "%Y/%m/%d %H:%M")).unique(KEY, keep="first")


def z(s, ref):
    f = lambda x: np.log(np.clip(x.astype(float), 1e-7, 1 - 1e-7) / (1 - np.clip(x.astype(float), 1e-7, 1 - 1e-7)))
    return (f(s) - f(ref).mean()) / f(ref).std()


out = []
for ds, stem in SETS.items():
    pat = patterns(ROOT / f"data/raw/aml_meta/{stem}_Patterns.txt")
    pos = (pl.scan_parquet(ROOT / f"data/processed/{ds}.parquet").filter((pl.col("split") == "val") & (pl.col("label") == 1))
           .select(["txn_id"] + KEY).collect().join(pat, on=KEY, how="left").unique("txn_id")
           .with_columns(pl.col("pattern").fill_null("(no listed pattern)")))
    d = ROOT / "results/scores" / ds
    a, b = np.load(d / f"{ds}__fm_all__val.npz"), np.load(d / "xgb__val.npz")
    assert (a["id"] == b["id"]).all() and (a["y"] == b["y"]).all()
    w = [json.loads(l) for l in open(ROOT / "results/blend.jsonl")]
    w = [r["w"] for r in w if r["ds"] == ds and r["split"] == "val" and r["fm_tag"] == f"{ds}__fm_all" and r["xgb"] == "xgb"][-1]
    S = {"fm": a["s"], "xgb": b["s"], "blend": w * z(a["s"], a["s"]) + (1 - w) * z(b["s"], b["s"])}
    y = a["y"].astype(int)
    thr = {(m, q): np.quantile(s[y == 0], 1 - q) for m, s in S.items() for q in (.001, .01)}
    base = pl.DataFrame({"txn_id": a["id"], **{m: s for m, s in S.items()}}).with_columns(pl.col("txn_id").cast(pos["txn_id"].dtype))
    j = pos.join(base, on="txn_id", how="inner"); assert j.height == y.sum() == pos.height, (j.height, y.sum(), pos.height)
    for (p,), g in sorted(j.group_by("pattern")):
        r = dict(ds=ds, pattern=p, n=g.height, w_fm=w)
        for m in S:
            for q in (.001, .01):
                r[f"{m}_rec@{q}"] = round(float((g[m].to_numpy() > thr[m, q]).mean()), 4)
        out.append(r)
with open(ROOT / "results/pattern_val_v01.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in out)
d = pl.DataFrame(out)
pl.Config.set_ascii_tables(True); pl.Config.set_tbl_rows(80); pl.Config.set_tbl_cols(20)
print(d.select("ds", "pattern", "n", "^.*0.001$", ))
t = d.with_columns([(pl.col(c) * pl.col("n")).alias(c) for c in d.columns if "rec@" in c]).group_by("pattern").agg(pl.col("n").sum(), *[pl.col(c).sum() for c in d.columns if "rec@" in c])
print(t.with_columns([(pl.col(c) / pl.col("n")).round(3).alias(c) for c in d.columns if "rec@" in c]).sort("n"))
