"""Score saved XGBoost models (results/baselines/<ds>_<tag>.ubj) on validation -> results/scores/<ds>/<tag>__val.npz.
Rebuilds the same feature list and category levels as baseline_xgb.run (base features only, no extras).
Usage: python models/score_xgb.py <ds> <tag> [<tag> ...]
"""
import sys, pathlib
import numpy as np, polars as pl, xgboost as xgb

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))
import baseline_xgb as bx


def score(ds, tags):
    df = pl.read_parquet(bx.FEAT / f"{ds}.parquet")
    va = df.filter(pl.col("split") == "val")
    for tag in tags:
        out = ROOT / "results/scores" / ds / f"{tag}__val.npz"
        if out.exists():
            print("exists", out.name); continue
        bst = xgb.Booster(); bst.load_model(bx.RES / "baselines" / f"{ds}_{tag}.ubj")
        feats = bst.feature_names
        cats = {c: df[c].cast(pl.String).drop_nulls().unique().sort().to_list() for c in feats if df[c].dtype == pl.Categorical}
        d = xgb.DMatrix(bx.to_pandas(va, feats, cats), enable_categorical=True)
        it = int(bst.attr("best_iteration")) if bst.attr("best_iteration") is not None else bst.num_boosted_rounds() - 1
        s = bst.predict(d, iteration_range=(0, it + 1))
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, id=va["txn_id"].to_numpy(), y=va["label"].to_numpy(), s=s)
        print(f"{ds} {tag}: best_iter {it}, {len(s):,} rows", flush=True)


if __name__ == "__main__":
    score(sys.argv[1], sys.argv[2:])
