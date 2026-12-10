"""Fine-tune LedgerFM (or a same-size scratch model) on one dataset's labels. Val metrics only.

Usage:
  python -u models/finetune.py --ds aml_hi_small --init checkpoints/fm_all/best.pt [--label-frac 0.01]
  python -u models/finetune.py --ds aml_hi_small --init scratch          # no-pretraining baseline
The best state (by val PR-AUC) is saved for the one-time test run.
"""
import argparse, json, pathlib, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ledgerfm.data import TokenStore, pack, make_batch, row_windows
from ledgerfm.model import LedgerFM, Config
from ledgerfm.tokens import INT_FIELDS
from ledgerfm.infer import run_rows
from ledgerfm.metrics import evaluate, label_keep
from ledgerfm.stop import stop_requested, StopRequested, atomic_save, cap_gpu, EXIT_STOPPED


class Scorer(nn.Module):
    def __init__(self, fm, n_tab=0, linear=False):
        super().__init__()
        self.fm, self.n_tab = fm, n_tab
        d = fm.c.d
        if n_tab:  # track C: tabular velocity features through a small branch, joined at the head
            self.tab = nn.Sequential(nn.Linear(n_tab, 64), nn.GELU(), nn.Linear(64, 64))
            d += 64
        self.head = nn.Linear(d, 1) if linear else nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, 1))

    def score(self, h, tab=None):
        if self.n_tab:
            h = torch.cat([h, self.tab(tab.to(h.dtype))], -1)
        return self.head(h).squeeze(-1)

    def forward(self, ints, fl, seg, pos, tab=None):
        return self.score(self.fm.encode(ints, fl, seg, pos), tab)


TAB_COLS = ["s_n_prev", "s_gap_s", "s_cnt_1h", "s_cnt_24h", "s_cnt_7d", "s_sumlamt_1h", "s_sumlamt_24h", "s_sumlamt_7d",
            "s_lamt_dev", "r_n_prev", "r_gap_s", "r_cnt_1h", "r_cnt_24h", "r_cnt_7d", "r_sumlamt_1h", "r_sumlamt_24h",
            "r_sumlamt_7d", "new_pair", "lamt"]


def tab_features(st, ds, kind):
    """[N, k] float16 aligned to the store's rows (zeros for unscored context rows). kind: base | ent (base + e_* columns)."""
    import polars as pl
    base = ds.split("__")[0]
    f = pl.read_parquet(ROOT / f"data/features/{base}.parquet", columns=["txn_id"] + TAB_COLS)
    if kind == "ent":
        f = f.join(pl.read_parquet(ROOT / f"data/features/{base}__ent.parquet"), on="txn_id", how="left")
    cols = [c for c in f.columns if c != "txn_id"]
    sgn = lambda e: e.sign() * e.abs().log1p()  # counts, sums, gaps and ratios on one compressed scale
    f = f.select("txn_id", *[sgn(pl.col(c).cast(pl.Float64)).fill_null(0).fill_nan(0).clip(-30, 30).alias(c) for c in cols])
    j = pl.DataFrame({"txn_id": np.asarray(st.txn_id)}).join(f, on="txn_id", how="left", maintain_order="left")
    T = j.drop("txn_id").fill_null(0).to_numpy().astype(np.float16)
    return T, cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True); ap.add_argument("--init", required=True)
    ap.add_argument("--label-frac", type=float, default=1.0); ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--head_lr", type=float, default=1e-3); ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--patience", type=int, default=4); ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0, help="training + label-subset seed; >0 adds _s<seed> to the tag")
    ap.add_argument("--freeze", action="store_true", help="linear-probe style: train only the head")
    ap.add_argument("--attn", default="", choices=["", "causal", "bidir"], help="override the checkpoint's attention")
    ap.add_argument("--val-label-frac", type=float, default=1.0,
                    help="labels used for early stopping and the F1 threshold; metrics are still reported on all of val")
    ap.add_argument("--log", default="finetune", help="results/<log>.jsonl")
    ap.add_argument("--tab", default="", choices=["", "base", "ent"], help="track C: tabular branch at the head")
    ap.add_argument("--train-top", type=int, default=0, help="track C: train only the top k transformer layers (+ head)")
    ap.add_argument("--linear-head", action="store_true", help="track C: logistic head instead of the MLP")
    a = ap.parse_args()
    dev = a.device; cap_gpu()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    if a.init == "scratch":
        cfg = Config(**json.load(open(ROOT / "checkpoints/fm_all/args.json"))["cfg"]) \
            if (ROOT / "checkpoints/fm_all/args.json").exists() else Config()
        fm = LedgerFM(cfg); init_name = "scratch"
    else:
        s = torch.load(ROOT / a.init, map_location="cpu", weights_only=False)
        fm = LedgerFM(Config(**s["cfg"])); fm.load_state_dict(s["model"]); init_name = pathlib.Path(a.init).parent.name
    if a.attn:
        fm.c.attn = a.attn
    st = TokenStore(a.ds)
    if st.ints.shape[1] > len(INT_FIELDS):  # merged ledger: direction + gap-to-any-event inputs
        fm.add_extra()
    L = fm.c.max_len; bidir = fm.c.attn == "bidir"
    T = None
    if a.tab:
        T, tab_cols = tab_features(st, a.ds, a.tab)
        print(f"  tabular branch: {len(tab_cols)} features", flush=True)
    model = Scorer(fm, 0 if T is None else T.shape[1], a.linear_head).to(dev)
    if a.train_top:
        for n_, p_ in model.fm.named_parameters():
            p_.requires_grad_(n_.startswith("ln.") or any(n_.startswith(f"blocks.{i}.") for i in range(fm.c.layers - a.train_top, fm.c.layers)))
    if a.freeze:
        for p in model.fm.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW([{"params": [p for p in model.fm.parameters() if p.requires_grad], "lr": a.lr},
                             {"params": [p for n, p in model.named_parameters() if not n.startswith("fm.")], "lr": a.head_lr}], weight_decay=0.01)
    lab = np.asarray(st.label); keep = label_keep(np.asarray(st.txn_id), a.label_frac, a.seed) & st.score
    vmask = (np.asarray(st.split) == 1) & st.score  # scored validation rows
    s0, l0 = st.train_chunks(L, rng, 0, 0)
    tr_pos = int((lab[(np.asarray(st.split) == 0)] * keep[np.asarray(st.split) == 0]).sum())
    tr_n = int(keep[np.asarray(st.split) == 0].sum())
    pw = float(min(100.0, np.sqrt((tr_n - tr_pos) / max(tr_pos, 1))))
    tag = a.tag or f"{a.ds}__{init_name}{'_frz' if a.freeze else ''}{'' if a.label_frac >= 1 else f'_lf{a.label_frac}'}{f'_s{a.seed}' if a.seed else ''}" \
        + ("" if a.val_label_frac >= 1 else f"_vl{a.val_label_frac}") + (f"_{a.attn}" if a.attn else "")
    vkeep = label_keep(np.asarray(st.txn_id), a.val_label_frac, a.seed)[vmask]
    print(f"[ft] {tag}: train labels {tr_n:,} (pos {tr_pos:,}), pos_weight {pw:.1f}", flush=True)

    # oversample chunks that contain kept positives so rare-label runs still see them
    cum = np.r_[0, np.cumsum(lab * keep)]
    if bidir:  # one labelled row per window; 10% of sampled windows end at a positive
        tr_rows = np.flatnonzero((np.asarray(st.split) == 0) & keep)
        tr_p, tr_nrows = tr_rows[lab[tr_rows] == 1], tr_rows[lab[tr_rows] == 0]
        pw = 1.0
    has_pos = (cum[s0 + l0] - cum[s0]) > 0
    p_chunk = np.where(has_pos, 10.0, 1.0); p_chunk /= p_chunk.sum()

    def val_scores():
        out = np.full(st.N, np.nan, np.float32)
        def fn(h, idx):
            tb = None if T is None else torch.from_numpy(T[idx].astype(np.float32)).to(h.device)
            out[idx] = torch.sigmoid(model.score(h, tb)).cpu().numpy()
        model.eval()  # head dropout off too (before 2026-12-09 only the encoder was in eval mode here)
        run_rows(model.fm, st, L, {1}, fn, device=dev)
        model.train()
        return out[vmask], lab[vmask]

    def train_step(step):
        if bidir:
            n = a.bs * 8
            pick = np.r_[rng.choice(tr_p, n // 10), rng.choice(tr_nrows, n - n // 10)]; rng.shuffle(pick)
            ws, wl = row_windows(st, pick, L)
            rows = pack(wl, L, np.arange(n))[:a.bs]
            ints, fl, seg, pos, idx = make_batch(st, ws, wl, rows, L)
        else:
            ch = rng.choice(len(s0), size=a.bs * 4, p=p_chunk)
            rows = pack(l0, L, ch)[:a.bs]
            ints, fl, seg, pos, idx = make_batch(st, s0, l0, rows, L)
        idx_np = idx.numpy(); ok = idx_np >= 0
        if bidir:
            sg = seg.numpy(); last = np.zeros_like(ok)
            last[:, :-1] = (sg[:, :-1] > 0) & (sg[:, :-1] != sg[:, 1:]); last[:, -1] = sg[:, -1] > 0
            ok = ok & last
        y = np.zeros(idx_np.shape, np.float32); w = np.zeros(idx_np.shape, np.float32)
        y[ok] = lab[idx_np[ok]]; w[ok] = keep[idx_np[ok]]
        with torch.autocast(dev, dtype=torch.bfloat16):
            tb = None
            if T is not None:
                tb = torch.from_numpy(T[np.maximum(idx_np, 0)].astype(np.float32) * (idx_np >= 0)[..., None]).to(dev)
            logit = model(ints.to(dev), fl.to(dev), seg.to(dev), pos.to(dev), tb).float()
        yt, wt = torch.from_numpy(y).to(dev), torch.from_numpy(w).to(dev)
        loss = (F.binary_cross_entropy_with_logits(logit, yt, reduction="none",
                pos_weight=torch.tensor(pw, device=dev)) * wt).sum() / wt.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % 100 == 0:
            print(f"  step {step}/{a.steps} loss {float(loss.detach()):.4f} ({spent + time.time()-t0:.0f}s)", flush=True)

    best, best_state, best_m, bad, t0 = -1, None, None, 0, time.time()
    hist, start, pending, spent = [], 1, False, 0.0
    rs = ROOT / "checkpoints/ft_resume" / f"{tag}.pt"; rs.parent.mkdir(parents=True, exist_ok=True)
    if rs.exists():
        z = torch.load(rs, map_location="cpu", weights_only=False)
        cur = {k: v for k, v in vars(a).items() if k in z["args"] or v != ap.get_default(k)}  # options added later
        if z["args"] != cur:
            raise SystemExit(f"{rs} was saved with different arguments; delete it to start over")
        model.load_state_dict(z["model"]); opt.load_state_dict(z["opt"])
        best, best_state, best_m, bad, hist, pending, spent = [z[k] for k in ("best", "best_state", "best_m", "bad", "hist", "pending", "spent")]
        start = z["step"] if pending else z["step"] + 1
        rng.bit_generator.state = z["np_rng"]; torch.set_rng_state(z["torch_rng"])
        if dev == "cuda":
            torch.cuda.set_rng_state(z["cuda_rng"])
        print(f"  resumed at step {z['step']}{' (evaluation pending)' if pending else ''}", flush=True)

    def save_state(step, pending):
        atomic_save(dict(args=vars(a), model=model.state_dict(), opt=opt.state_dict(), step=step, pending=pending, best=best,
                         best_state=best_state, best_m=best_m, bad=bad, hist=hist, spent=spent + time.time() - t0,
                         np_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state() if dev == "cuda" else None), rs)

    def stopped(step):
        print(f"STOPPED at step {step}", flush=True); sys.exit(EXIT_STOPPED)

    model.train()
    for step in range(start, a.steps + 1):
        if pending:  # resumed just before this step's evaluation: the training step itself is already done
            pending = False
        else:
            if stop_requested():
                save_state(step - 1, False); stopped(step - 1)
            train_step(step)
        if step % a.eval_every == 0 or step == a.steps:
            save_state(step, True)
            try:
                s, yv = val_scores()
            except StopRequested:
                stopped(step)
            sel = evaluate(yv[vkeep], s[vkeep]) if yv[vkeep].any() else dict(pr_auc=step / 1e9, thr=0.5)  # no positives: last step
            m = evaluate(yv, s) if a.val_label_frac >= 1 else evaluate(yv, s, thr=sel["thr"])
            m["sel_pr_auc"] = sel["pr_auc"]
            hist.append(dict(step=step, pr_auc=m["pr_auc"], sel=sel["pr_auc"]))
            print(f"  [val] step {step} PR-AUC {m['pr_auc']:.4f} ROC {m['roc_auc']:.4f} F1 {m['f1']:.3f}", flush=True)
            if sel["pr_auc"] > best:
                best, bad, best_m = sel["pr_auc"], 0, m
                np.save(rs.with_suffix(".val.npy"), s.astype(np.float32))  # best val scores, for the hard tests
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience:
                    break
    out = ROOT / "checkpoints/ft"; out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state={k: v.half() if v.is_floating_point() else v for k, v in best_state.items()},  # fp16 on disk (disk is tight)
                    cfg=fm.c.to_dict(), args=vars(a)), out / f"{tag}.pt")
    best_m.update(ds=a.ds, model=f"fm:{init_name}{'_frz' if a.freeze else ''}{f'_top{a.train_top}' if a.train_top else ''}{'_lin' if a.linear_head else ''}{f'_tab-{a.tab}' if a.tab else ''}", label_frac=a.label_frac,
                  split="val", seed=a.seed, val_label_frac=a.val_label_frac, attn=fm.c.attn, val_pos_sel=int((lab[vmask] * vkeep).sum()), train_pos=tr_pos, secs=round(spent + time.time() - t0), hist=hist, tag=tag)
    with open(ROOT / f"results/{a.log}.jsonl", "a") as f:
        f.write(json.dumps(best_m) + "\n")
    bs_f = rs.with_suffix(".val.npy")
    if bs_f.exists():  # results/scores/<dataset>/<tag>__val.npz (merged-ledger stores file under their base dataset)
        sd = ROOT / "results/scores" / a.ds.split("__")[0]; sd.mkdir(parents=True, exist_ok=True)
        np.savez(sd / f"{tag}__val.npz", id=np.asarray(st.txn_id)[vmask], y=lab[vmask], s=np.load(bs_f))
        bs_f.unlink()
    rs.unlink(missing_ok=True)
    print(f"[ft] {tag}: val PR-AUC {best_m['pr_auc']:.4f} (selected on {best:.4f})  ROC {best_m['roc_auc']:.4f}  R@1% {best_m['rec@1%fpr']:.3f}  "
          f"F1 {best_m['f1']:.3f}", flush=True)


if __name__ == "__main__":
    main()
