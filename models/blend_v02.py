"""v0.2 blend of a fine-tuned FM and XGBoost from saved validation scores (CPU only), with honest low-label rules.

The blend weight may only use the validation labels the run was allowed to see (label_keep at val_label_frac),
and is reported on all validation rows. Three rules:
  pick      w in {0,.1,..,1} with the best PR-AUC on the visible val labels (v0.1 rule)
  shrunk    w = (n*pick + K*W0) / (n + K), n = visible val positives, K = 30, W0 = 0.5 (C4: shrunk towards a prior)
  fixed     w = 0.5
Scores are z-scored logits (val mean/std, no labels needed) or rank-normal (--tf rank). Output: results/blend_v02.jsonl
Usage: python models/blend_v02.py --ds aml_hi_medium --fm <tag> --xgb <tag> --lf 0.1 [--seed 0]
"""
import argparse, json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ledgerfm.metrics import evaluate, label_keep

K, W0 = 30, 0.5


def z(s, tf="logit"):
    """logit: z-scored logits (exact order kept). rank: ranks mapped to normal quantiles (robust to extreme tails)."""
    if tf == "rank":
        from scipy.stats import norm, rankdata
        return norm.ppf((rankdata(s) - 0.5) / len(s))
    # clip only exact 0/1 so every distinct score stays distinct (a 1e-7 clip merged most of the tiny scores into ties)
    s = np.clip(np.asarray(s, np.float64), np.finfo(np.float64).tiny, np.nextafter(1.0, 0.0)); l = np.log(s) - np.log1p(-s)
    return (l - l.mean()) / l.std()


def load(ds, tag):
    f = np.load(ROOT / "results/scores" / ds / f"{tag}__val.npz")
    o = np.argsort(f["id"]); return f["id"][o], f["y"][o].astype(int), f["s"][o]


def blend(ds, fm, xgb, lf, seed=0, log=True, tf="logit"):
    i1, y1, s1 = load(ds, fm); i2, y2, s2 = load(ds, xgb)
    assert (i1 == i2).all() and (y1 == y2).all(), "val rows differ"
    zf, zx = z(s1, tf), z(s2, tf)
    vis = label_keep(i1, lf, seed) if lf < 1 else np.ones(len(i1), bool)
    n = int(y1[vis].sum())
    grid = [round(w, 1) for w in np.linspace(0, 1, 11)]
    from sklearn.metrics import average_precision_score as ap
    w_pick = max(grid, key=lambda w: ap(y1[vis], (w * zf + (1 - w) * zx)[vis])) if n else W0
    w_shr = round((n * w_pick + K * W0) / (n + K), 3)
    r = dict(ds=ds, fm_tag=fm, xgb_tag=xgb, tf=tf, lf=lf, seed=seed, vis_pos=n, w_pick=w_pick, w_shrunk=w_shr)
    for name, w in (("fm", 1.0), ("xgb", 0.0), ("pick", w_pick), ("shrunk", w_shr), ("fixed", W0)):
        r[name] = round(evaluate(y1, w * zf + (1 - w) * zx)["pr_auc"], 4)
    if log:
        with open(ROOT / "results/blend_v02.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
    return r


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--ds", required=True); ap_.add_argument("--fm", required=True); ap_.add_argument("--xgb", required=True)
    ap_.add_argument("--lf", type=float, default=1.0); ap_.add_argument("--seed", type=int, default=0)
    ap_.add_argument("--tf", default="logit", choices=["logit", "rank"])
    a = ap_.parse_args()
    print(blend(a.ds, a.fm, a.xgb, a.lf, a.seed, tf=a.tf))
