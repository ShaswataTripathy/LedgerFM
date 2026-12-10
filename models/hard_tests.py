"""Hard multi-account tests on VALIDATION, from cached v0.1 scores (no test or holdout rows).

all       every validation row (the usual PR-AUC)
matched   only ACH payments to a new counterparty, laundering and legitimate alike: the payment-type shortcut is gone
unlisted  listed-pattern laundering removed; positives are the remaining laundering
unl+match both restrictions
PR-AUC depends on the base rate, so `base` (positive share) is given; compare models within a row, not across rows.
Output: results/hard_val_v01.jsonl
"""
import json, pathlib
import numpy as np, polars as pl
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc

ROOT = pathlib.Path(__file__).resolve().parents[1]
src = (ROOT / "models/pattern_report.py").read_text(encoding="utf-8").split("\nout = []")[0]
exec(compile(src, str(ROOT / "models/pattern_report.py"), "exec"))

rows = []
for ds, stem in SETS.items():
    pat = patterns(ROOT / f"data/raw/aml_meta/{stem}_Patterns.txt")
    pos = (pl.scan_parquet(ROOT / f"data/processed/{ds}.parquet").filter((pl.col("split") == "val") & (pl.col("label") == 1))
           .select(["txn_id"] + KEY).collect().join(pat, on=KEY, how="inner")["txn_id"].unique())
    f = (pl.scan_parquet(ROOT / f"data/features/{ds}.parquet").filter(pl.col("split") == "val")
         .select("txn_id", "new_pair", pl.col("channel").cast(pl.String)).collect())
    d = ROOT / "results/scores" / ds
    a, b = np.load(d / f"{ds}__fm_all__val.npz"), np.load(d / "xgb__val.npz")
    assert (a["id"] == b["id"]).all()
    w = [r["w"] for r in map(json.loads, open(ROOT / "results/blend.jsonl"))
         if r["ds"] == ds and r["split"] == "val" and r["fm_tag"] == f"{ds}__fm_all" and r["xgb"] == "xgb"][-1]
    S = {"fm": a["s"], "xgb": b["s"], "blend": w * z(a["s"], a["s"]) + (1 - w) * z(b["s"], b["s"])}
    j = pl.DataFrame({"txn_id": a["id"]}).with_columns(pl.col("txn_id").cast(f["txn_id"].dtype)).join(f, on="txn_id", how="left", maintain_order="left")
    hard = ((j["channel"] == "ACH") & (j["new_pair"] == 1)).to_numpy()
    listed = j["txn_id"].is_in(pos.cast(f["txn_id"].dtype).to_list()).to_numpy()
    y = a["y"].astype(int)
    assert listed.sum() == len(pos) and y[listed].all()
    for name, m in {"all": np.ones(len(y), bool), "matched": hard, "unlisted": ~listed, "unl+match": ~listed & hard}.items():
        r = dict(ds=ds, test=name, n=int(m.sum()), pos=int(y[m].sum()), base=round(float(y[m].mean()), 5))
        for k, s in S.items():
            r[f"{k}_ap"] = round(float(ap(y[m], s[m])), 4); r[f"{k}_auc"] = round(float(auc(y[m], s[m])), 4)
        rows.append(r)
with open(ROOT / "results/hard_val_v01.jsonl", "w") as fh:
    fh.writelines(json.dumps(r) + "\n" for r in rows)
pl.Config.set_ascii_tables(True); pl.Config.set_tbl_rows(40); pl.Config.set_tbl_cols(20); pl.Config.set_tbl_width_chars(160)
print(pl.DataFrame(rows))
