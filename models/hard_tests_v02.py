"""Hard multi-account tests on VALIDATION for any saved score files (v0.2). Same tests as models/hard_tests.py:

all        every validation row
matched    only ACH payments to a new counterparty (the payment-type shortcut is gone)
unlisted   listed-pattern laundering removed; positives are the remaining laundering
unl+match  both
Only sets with a pattern file (Small/Medium). Never HI-Large: its pattern file would reveal holdout labels.
Usage: python models/hard_tests_v02.py <glob over results/scores/<ds>/, e.g. "ent*__val.npz"> [more globs]
Output: appends to results/hard_val_v02.jsonl
"""
import json, pathlib, sys
import numpy as np, polars as pl
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc

ROOT = pathlib.Path(__file__).resolve().parents[1]
src = (ROOT / "models/pattern_report.py").read_text(encoding="utf-8").split("\nout = []")[0]
exec(compile(src, str(ROOT / "models/pattern_report.py"), "exec"))  # SETS, KEY, patterns()


def masks(ds):
    stem = SETS[ds]
    pat = patterns(ROOT / f"data/raw/aml_meta/{stem}_Patterns.txt")
    pos = (pl.scan_parquet(ROOT / f"data/processed/{ds}.parquet").filter((pl.col("split") == "val") & (pl.col("label") == 1))
           .select(["txn_id"] + KEY).collect().join(pat, on=KEY, how="inner")["txn_id"].unique())
    f = (pl.scan_parquet(ROOT / f"data/features/{ds}.parquet").filter(pl.col("split") == "val")
         .select("txn_id", "label", "new_pair", pl.col("channel").cast(pl.String)).collect())
    f = f.with_columns(pl.col("txn_id").is_in(pos.implode()).alias("listed"),
                       ((pl.col("channel") == "ACH") & (pl.col("new_pair") == 1)).alias("hard"))
    return f.select("txn_id", "label", "listed", "hard")


if __name__ == "__main__":
    globs = sys.argv[1:] or ["*__val.npz"]
    rows = []
    for ds in SETS:
        files = sorted({p for g in globs for p in (ROOT / "results/scores" / ds).glob(g)})
        if not files:
            continue
        mk = masks(ds)
        for p in files:
            z = np.load(p)
            j = mk.join(pl.DataFrame({"txn_id": z["id"].astype(np.int64), "s": z["s"].astype(np.float64)}),
                        on="txn_id", how="inner")
            assert j.height == mk.height, (p, j.height, mk.height)
            y, s = j["label"].to_numpy().astype(int), j["s"].to_numpy()
            hard, listed = j["hard"].to_numpy(), j["listed"].to_numpy()
            for name, m in {"all": np.ones(len(y), bool), "matched": hard, "unlisted": ~listed, "unl+match": ~listed & hard}.items():
                rows.append(dict(ds=ds, model=p.name.replace("__val.npz", ""), test=name, n=int(m.sum()), pos=int(y[m].sum()),
                                 ap=round(float(ap(y[m], s[m])), 4), auc=round(float(auc(y[m], s[m])), 4)))
    with open(ROOT / "results/hard_val_v02.jsonl", "a") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    pl.Config.set_ascii_tables(True); pl.Config.set_tbl_rows(200); pl.Config.set_tbl_width_chars(200)
    d = pl.DataFrame(rows)
    print(d.pivot(on="test", index=["ds", "model"], values="ap").sort("ds", "model"))
