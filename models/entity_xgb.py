"""B2/B3 XGBoost runs on validation: entity features (build/entity_feats.py) and the channel-blind check.

variants
  xgb           the usual 29 causal features
  ent_acct      + account-level entity features (receiver fan-in, sender inflow / pass-through, two-hop fan-in)
  ent           + owner-level ones as well (accounts.csv links)
  nochan        xgb without `channel` (channel-blind)
  ent_nochan    ent without `channel`
  canon, canon_ent, full, full_ent   IEEE-CIS (B6): canonical-field or all-column XGBoost, without / with shared-entity features
Log: results/entity_v02.jsonl (resumable). Scores: results/scores/<ds>/<tag>__val.npz for models/hard_tests_v02.py.
Usage: python -u models/entity_xgb.py --sets a,b --variants x,y --seeds 0,1,2 --lf 1.0
"""
import sys, json, pathlib
import polars as pl

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))
import baseline_xgb as bx

LOG = "entity_v02"
OWNER = ("e_o_", "e_ro_", "e_same_owner")


def arg(k, d):
    a = sys.argv
    return a[a.index(k) + 1] if k in a else d


def done():
    f = ROOT / f"results/{LOG}.jsonl"
    return {json.loads(l)["model"] + "|" + json.loads(l)["ds"] for l in open(f)} if f.exists() else set()


if __name__ == "__main__":
    sets = arg("--sets", "aml_hi_small,aml_li_small,aml_hi_medium,aml_li_medium,aml_hi_large").split(",")
    variants = arg("--variants", "xgb,ent_acct,ent,nochan,ent_nochan").split(",")
    seeds = [int(s) for s in arg("--seeds", "0").split(",")]
    lf = float(arg("--lf", "1.0"))
    for seed in seeds:
        for ds in sets:
            ent = None
            for v in variants:
                tag = f"{v}{'' if lf >= 1 else f'_lf{lf}'}{f'_s{seed}' if seed else ''}" + ("" if lf >= 1 else f"_vl{lf}")
                if f"{tag}|{ds}" in done():
                    print(f"skip {ds} {tag}", flush=True); continue
                extra = None
                if "ent" in v:
                    if ent is None:
                        ent = pl.read_parquet(ROOT / f"data/features/{ds}__ent.parquet")
                    extra = ent if v != "ent_acct" else ent.select([c for c in ent.columns if not c.startswith(OWNER)])
                bx.run(ds, canonical_only=v.startswith("canon"), label_frac=lf, extra=extra, prefix=v, seed=seed, val_label_frac=lf, log=LOG,
                       drop=("channel",) if v.endswith("nochan") else (), save_scores=True)
