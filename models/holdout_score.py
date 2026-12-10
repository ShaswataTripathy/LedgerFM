"""v0.2 holdout scoring: run every frozen arm over the holdout world (build/holdout_world.py) and save SCORES ONLY.

Each model is scored on the slice's val rows (used to fit blend weights and z-transforms) and on the target rows:
  --real     world aml_hi_large_ho, target = holdout (split 3). Requires --confirm and results/FREEZE_v02.json.
  --dry-run  world aml_hi_large_dry, target = the slice's test split (already used for v0.1), to check the pipeline;
             val PR-AUC of every arm must match its logged value.
Writes results/holdout[_dry]/scores/<arm>.npz with txn_id, split, s. Labels are not read here except in --dry-run.
Usage: python -u models/holdout_score.py --dry-run | --real --confirm
"""
import argparse, json, pathlib, sys, time
import numpy as np, polars as pl, torch, xgboost as xgb

sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "models"))
from ledgerfm.data import TokenStore
from ledgerfm.model import LedgerFM, Config
from ledgerfm.infer import run_rows
from baseline_xgb import to_pandas
from finetune import Scorer

DS = "aml_hi_large"
FM_ARMS = ["fm_v01", "fm_v01_lf0.1",
           "a1_both_s0", "a1_both_s0_s1", "a1_both_s0_s2",
           "c2_top2_lf0.1", "c2_top2_lf0.1_s1", "c2_top2_lf0.1_s2",
           "c2_top2_lf0.01", "c2_top2_lf0.01_s1", "c2_top2_lf0.01_s2"]
XGB_ARMS = ["xgb", "xgb_lf0.1",
            "xgb_lf0.1_vl0.1", "xgb_lf0.1_s1_vl0.1", "xgb_lf0.1_s2_vl0.1",
            "xgb_lf0.01_vl0.01", "xgb_lf0.01_s1_vl0.01", "xgb_lf0.01_s2_vl0.01"]


def logged():
    """val PR-AUC and best_iter as logged at training time."""
    out = {}
    for f in ("baselines", "baselines_v02"):
        for l in open(ROOT / f"results/{f}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["ds"] == DS and r["split"] == "val":
                out[r["model"]] = r
    for f in ("finetune", "finetune_v02"):
        for l in open(ROOT / f"results/{f}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r.get("tag", "").startswith(DS + "__"):
                out[r["tag"].split("__", 1)[1]] = r
    return out


def score_fm(arm, st, splits, device):
    ck = torch.load(ROOT / "checkpoints/ft" / f"{DS}__{arm}.pt", map_location="cpu", weights_only=False)
    model = Scorer(LedgerFM(Config(**ck["cfg"])))
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state"].items()})
    model.to(device).eval()
    out = np.full(st.N, np.nan, np.float32)

    def fn(h, idx):
        out[idx] = torch.sigmoid(model.head(h)).squeeze(-1).float().cpu().numpy()
    run_rows(model.fm, st, model.fm.c.max_len, set(splits), fn, device=device)
    m = np.isin(np.asarray(st.split), splits)
    assert not np.isnan(out[m]).any(), "some rows were not scored"
    return np.asarray(st.txn_id)[m], np.asarray(st.split)[m], out[m]


def score_xgb(arm, world, splits, best_iter):
    bst = xgb.Booster(); bst.load_model(ROOT / "results/baselines" / f"{DS}_{arm}.ubj")
    feats = bst.feature_names
    ref = pl.read_parquet(ROOT / f"data/features/{DS}.parquet", columns=feats)  # category levels exactly as in training
    cats = {c: ref[c].cast(pl.String).drop_nulls().unique().sort().to_list() for c in feats if ref[c].dtype == pl.Categorical}
    del ref
    ids, sp, ss = [], [], []
    code = {"val": 1, "test": 2, "holdout": 3}
    for p in sorted((ROOT / "data/features" / world).glob("part_*.parquet")):
        df = pl.read_parquet(p, columns=["txn_id", "split", *feats]).filter(pl.col("split").replace_strict(code, default=-1).is_in(splits))
        d = xgb.DMatrix(to_pandas(df, feats, cats), enable_categorical=True)
        ids.append(df["txn_id"].to_numpy()); sp.append(df["split"].replace_strict(code).to_numpy().astype(np.int8))
        ss.append(bst.predict(d, iteration_range=(0, best_iter + 1)).astype(np.float32))
    return np.concatenate(ids), np.concatenate(sp), np.concatenate(ss)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true"); g.add_argument("--real", action="store_true")
    ap.add_argument("--confirm", action="store_true"); ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.real:
        if not a.confirm:
            sys.exit("refusing: pass --confirm (the holdout is scored exactly once)")
        if not (ROOT / "results/FREEZE_v02.json").exists():
            sys.exit("refusing: results/FREEZE_v02.json missing (freeze before scoring)")
    world, target = ("aml_hi_large_ho", 3) if a.real else ("aml_hi_large_dry", 2)
    out = ROOT / ("results/holdout" if a.real else "results/holdout_dry") / "scores"; out.mkdir(parents=True, exist_ok=True)
    log = logged(); only = set(filter(None, a.only.split(",")))
    st = TokenStore(world)
    for arm in FM_ARMS + XGB_ARMS:
        if (only and arm not in only) or (out / f"{arm}.npz").exists():
            continue
        t0 = time.time()
        if arm in FM_ARMS:
            ids, sp, s = score_fm(arm, st, [1, target], a.device)
        else:
            ids, sp, s = score_xgb(arm, world, [1, target], log[arm]["best_iter"])
        np.savez(out / f"{arm}.npz", txn_id=ids, split=sp, s=s)
        msg = f"[score] {arm}: {len(s):,} rows ({(sp == target).sum():,} target)  {time.time()-t0:.0f}s"
        if a.dry_run:  # pipeline check on rows whose labels were already used
            from ledgerfm.metrics import evaluate
            tid = np.asarray(st.txn_id); o = np.argsort(tid)
            y = np.asarray(st.label)[o[np.searchsorted(tid[o], ids)]]
            v = evaluate(y[sp == 1], s[sp == 1])["pr_auc"]; t = evaluate(y[sp == 2], s[sp == 2])["pr_auc"]
            msg += f"  val PR-AUC {v:.4f} (logged {log[arm]['pr_auc']:.4f}, diff {v - log[arm]['pr_auc']:+.4f})  test {t:.4f}"
        print(msg, flush=True)


if __name__ == "__main__":
    main()
