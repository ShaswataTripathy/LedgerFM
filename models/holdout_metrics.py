"""v0.2 holdout metrics, computed ONCE from the saved scores (models/holdout_score.py). Rules: results/FREEZE_v02.md.

Arms per label level L (fine-tune seed k is paired with the XGBoost seed k fitted at the same label fraction):
  L=100%: v0.2 FM a1_both_s0 seeds 0,1,2 / xgb (one model) / v0.1 FM fm_v01
  L=10%:  v0.2 FM c2_top2_lf0.1 seeds 0,1,2 / xgb_lf0.1_vl0.1 seeds 0,1,2 / v0.1 FM fm_v01_lf0.1 with xgb_lf0.1
  L=1%:   v0.2 FM c2_top2_lf0.01 seeds 0,1,2 / xgb_lf0.01_vl0.01 seeds 0,1,2 (no v0.1 arm)
Blend: logit of each score, z-scored with mean/std of that model's val scores; weight w in {0,.1,..,1} picked by
PR-AUC on the val labels the run could see (label_keep(txn_id, L, seed); all val labels for L=100% and for v0.1).
Primary (one per level): mean over seeds of PR-AUC(v0.2 blend) - mean over seeds of PR-AUC(xgb), with a 95% percentile
interval from a bootstrap over days (B=1000, same resamples for every arm). Point estimates are exact; intervals use
1M equal-count score bins (bin error reported).
Usage: python -u models/holdout_metrics.py --dry-run | --real
"""
import argparse, json, pathlib, sys
import numpy as np, polars as pl

sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "models"))
from ledgerfm.metrics import evaluate, label_keep
from sklearn.metrics import average_precision_score as ap

GRID = [round(w, 1) for w in np.linspace(0, 1, 11)]
B, NB, BOOT_SEED = 1000, 1_000_000, 20261209
LEVELS = {
    "100%": dict(lf=1.0, fm=["a1_both_s0", "a1_both_s0_s1", "a1_both_s0_s2"], xgb=["xgb"] * 3,
                 v01=("fm_v01", "xgb")),
    "10%": dict(lf=0.1, fm=["c2_top2_lf0.1", "c2_top2_lf0.1_s1", "c2_top2_lf0.1_s2"],
                xgb=["xgb_lf0.1_vl0.1", "xgb_lf0.1_s1_vl0.1", "xgb_lf0.1_s2_vl0.1"], v01=("fm_v01_lf0.1", "xgb_lf0.1")),
    "1%": dict(lf=0.01, fm=["c2_top2_lf0.01", "c2_top2_lf0.01_s1", "c2_top2_lf0.01_s2"],
               xgb=["xgb_lf0.01_vl0.01", "xgb_lf0.01_s1_vl0.01", "xgb_lf0.01_s2_vl0.01"], v01=None),
}


def logit(s):
    s = np.clip(np.asarray(s, np.float64), np.finfo(np.float64).tiny, np.nextafter(1.0, 0.0))
    return np.log(s) - np.log1p(-s)


class Data:
    def __init__(self, real):
        self.dir = ROOT / ("results/holdout" if real else "results/holdout_dry")
        world = "aml_hi_large_ho" if real else "aml_hi_large_dry"
        self.target = 3 if real else 2
        tok = ROOT / "data/tokens" / world
        tid = np.load(tok / "txn_id.npy"); o = np.argsort(tid)
        self._tid, self._lab = tid[o], np.load(tok / "label.npy")[o]
        ref = np.load(self.dir / "scores" / "xgb.npz")
        o = np.argsort(ref["txn_id"]); self.ids, self.split = ref["txn_id"][o], ref["split"][o]
        self.y = self._lab[np.searchsorted(self._tid, self.ids)].astype(np.int8)
        self.v, self.t = self.split == 1, self.split == self.target
        src = ROOT / ("data/holdout/aml_hi_large_v02.parquet" if real else "data/processed/aml_hi_large.parquet")
        ts = pl.read_parquet(src, columns=["txn_id", "ts"]).sort("txn_id")
        tt = self.ids[self.t]
        day = ts["ts"].dt.date().to_numpy()[np.searchsorted(ts["txn_id"].to_numpy(), tt)]
        self.days, self.day = np.unique(day, return_inverse=True)
        self.week = ((day - self.days[0]).astype("timedelta64[D]").astype(int) // 7)
        self.cache = {}

    def s(self, arm):
        if arm not in self.cache:
            f = np.load(self.dir / "scores" / f"{arm}.npz"); o = np.argsort(f["txn_id"])
            assert (f["txn_id"][o] == self.ids).all(), f"{arm}: rows differ"
            self.cache[arm] = f["s"][o].astype(np.float64)
        return self.cache[arm]


def blend(D, fm, xg, lf, seed):
    zs = []
    for arm in (fm, xg):
        l = logit(D.s(arm)); mu, sd = l[D.v].mean(), l[D.v].std(); zs.append((l - mu) / sd)
    vis = label_keep(D.ids[D.v], lf, seed) if lf < 1 else np.ones(D.v.sum(), bool)
    yv = D.y[D.v][vis]
    w = max(GRID, key=lambda w: ap(yv, (w * zs[0] + (1 - w) * zs[1])[D.v][vis])) if yv.any() else 0.5
    return w, w * zs[0] + (1 - w) * zs[1]


class Boot:
    """Day-block bootstrap of PR-AUC with binned scores: same resamples for every arm."""
    def __init__(self, D):
        rng = np.random.default_rng(BOOT_SEED)
        nd = len(D.days)
        self.W = np.stack([np.bincount(rng.integers(0, nd, nd), minlength=nd) for _ in range(B)]).astype(np.float32)
        self.D = D

    def ap_reps(self, s):
        D = self.D; y = D.y[D.t]; s = s[D.t]
        n = len(s); nb = min(NB, n)
        o = np.argsort(-s, kind="stable"); b = np.empty(n, np.int64); b[o] = np.arange(n) * nb // n
        nd = len(D.days)
        P = np.bincount(D.day * nb + b, weights=y, minlength=nd * nb).reshape(nd, nb).astype(np.float32)
        N = np.bincount(D.day * nb + b, weights=1 - y, minlength=nd * nb).reshape(nd, nb).astype(np.float32)
        Wall = np.vstack([np.ones((1, nd), np.float32), self.W])  # row 0 = original sample
        out = []
        for i in range(0, B + 1, 50):
            Wc = Wall[i:i + 50]
            p = Wc @ P; q = Wc @ N
            tp = np.cumsum(p, 1, dtype=np.float64); fp = np.cumsum(q, 1, dtype=np.float64)
            prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
            out.append((p * prec).sum(1) / tp[:, -1])
        r = np.concatenate(out)
        return r[0], r[1:]  # binned point estimate on the original sample, B replicates


def ci(x):
    return [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]


def main():
    ap_ = argparse.ArgumentParser()
    g = ap_.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true"); g.add_argument("--real", action="store_true")
    a = ap_.parse_args()
    D = Data(a.real)
    out_f = D.dir / "metrics.json"
    if a.real and out_f.exists():
        sys.exit(f"refusing: {out_f} exists (the holdout is scored once)")
    BT = Boot(D)
    res = dict(n_target=int(D.t.sum()), days=[str(D.days[0]), str(D.days[-1])], n_days=len(D.days), levels={})
    yt = D.y[D.t]
    print(f"target rows {D.t.sum():,}  days {len(D.days)}  ({D.days[0]}..{D.days[-1]})", flush=True)

    def full(name, s):
        m = evaluate(yt, s[D.t]); pb, reps = BT.ap_reps(s)
        wk = {int(k): round(float(ap(yt[D.week == k], s[D.t][D.week == k])), 4) for k in np.unique(D.week)}
        r = dict(pr_auc=round(m["pr_auc"], 4), roc_auc=round(m["roc_auc"], 4), rec01=round(m["rec@0.1%fpr"], 4),
                 rec1=round(m["rec@1%fpr"], 4), pr_auc_ci=ci(reps), bin_err=round(float(pb - m["pr_auc"]), 5), by_week=wk)
        print(f"  {name:34s} PR-AUC {r['pr_auc']:.4f} {r['pr_auc_ci']}  ROC {r['roc_auc']:.4f}  R@1% {r['rec1']:.3f}  (bin err {r['bin_err']:+.5f})", flush=True)
        return r, m["pr_auc"], reps

    for lvl, c in LEVELS.items():
        print(f"[{lvl}]", flush=True)
        L = dict(arms={}, blend_w={})
        acc = {k: ([], []) for k in ("v02_blend", "v02_fm", "xgb")}
        for seed, (fm, xg) in enumerate(zip(c["fm"], c["xgb"])):
            w, sb = blend(D, fm, xg, c["lf"], seed)
            L["blend_w"][f"s{seed}"] = w
            for key, name, s in (("v02_fm", fm, D.s(fm)), ("xgb", xg, D.s(xg)), ("v02_blend", f"blend {fm} x {xg} w={w}", sb)):
                if key == "xgb" and lvl == "100%" and seed > 0:  # one XGBoost model at full labels
                    acc[key][0].append(acc[key][0][0]); acc[key][1].append(acc[key][1][0]); continue
                r, pt, reps = full(name, s); L["arms"][name] = r
                acc[key][0].append(pt); acc[key][1].append(reps)
        mean = {k: (float(np.mean(v[0])), np.mean(v[1], 0)) for k, v in acc.items()}
        L["mean_over_seeds"] = {k: round(v[0], 4) for k, v in mean.items()}
        d = mean["v02_blend"][0] - mean["xgb"][0]; dr = mean["v02_blend"][1] - mean["xgb"][1]
        L["PRIMARY_v02_blend_minus_xgb"] = dict(diff=round(d, 4), ci95=ci(dr), p_le0=round(float((dr <= 0).mean()), 4))
        d2 = mean["v02_fm"][0] - mean["xgb"][0]; dr2 = mean["v02_fm"][1] - mean["xgb"][1]
        L["v02_fm_minus_xgb"] = dict(diff=round(d2, 4), ci95=ci(dr2))
        print(f"  PRIMARY {lvl}: v0.2 blend - xgb = {d:+.4f}  95% CI {ci(dr)}", flush=True)
        if c["v01"]:
            fm1, xg1 = c["v01"]
            w1, sb1 = blend(D, fm1, xg1, 1.0, 0)
            r1, pt1, reps1 = full(f"v0.1 {fm1}", D.s(fm1)); L["arms"][f"v0.1 {fm1}"] = r1
            rb1, ptb1, repsb1 = full(f"v0.1 blend {fm1} x {xg1} w={w1}", sb1); L["arms"][f"v0.1 blend w={w1}"] = rb1
            if xg1 != c["xgb"][0]:
                rx1, _, _ = full(f"v0.1 {xg1}", D.s(xg1)); L["arms"][f"v0.1 {xg1}"] = rx1
            L["v02_blend_minus_v01_blend"] = dict(diff=round(mean["v02_blend"][0] - ptb1, 4), ci95=ci(mean["v02_blend"][1] - repsb1))
            print(f"  v0.2 blend - v0.1 blend = {mean['v02_blend'][0] - ptb1:+.4f}  95% CI {ci(mean['v02_blend'][1] - repsb1)}", flush=True)
        res["levels"][lvl] = L
    out_f.write_text(json.dumps(res, indent=1))
    print(f"[done] {out_f}", flush=True)


if __name__ == "__main__":
    main()
