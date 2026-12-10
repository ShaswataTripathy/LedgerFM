"""Inference over every row of a TokenStore with full causal history (overlapping windows)."""
import numpy as np
import torch
from .data import pack, make_batch, row_windows
from .stop import check_stop


def _scored(store):
    """Rows that may be scored (merged ledgers hold unscored context rows); all rows for plain stores."""
    sc = getattr(store, "score", None)
    return np.ones(len(store.split), bool) if sc is None else sc


def scored_windows(store, L, splits):
    """Eval windows whose scored part contains rows from `splits`. Returns starts, lens, score_from."""
    st, ln, sf = store.eval_chunks(L)
    sp = np.isin(np.asarray(store.split), list(splits)) & _scored(store)
    cum = np.r_[0, np.cumsum(sp)]
    keep = (cum[st + ln] - cum[st + sf]) > 0
    return st[keep], ln[keep], sf[keep]


@torch.no_grad()
def run_rows(model, store, L, splits, fn, bs=128, device="cuda"):
    """Call fn(h [n,d] tensor, row_idx [n] numpy) for every row in `splits`, each scored exactly once.
    Bidirectional models get one window per row, ending at that row, so no later row is ever visible."""
    if model.c.attn == "bidir":
        return _run_rows_bidir(model, store, L, splits, fn, bs, device)
    st, ln, sf = scored_windows(store, L, splits)
    rows = pack(ln, L, np.arange(len(st)))
    sp = np.asarray(store.split); want = np.isin(sp, list(splits)) & _scored(store)
    model.eval()
    for i in range(0, len(rows), bs):
        check_stop()
        r = rows[i:i + bs]
        ints, fl, seg, pos, idx = make_batch(store, st, ln, r, L)
        # mark which positions are scored: pos >= score_from of its chunk
        sfrom = np.zeros(idx.shape, np.int64)
        for b, chunks in enumerate(r):
            c = 0
            for ch in chunks:
                sfrom[b, c:c + ln[ch]] = sf[ch]; c += ln[ch]
        idx_np = idx.numpy()
        m = (idx_np >= 0) & (pos.numpy() >= sfrom)
        m[m] &= want[idx_np[m]]
        if not m.any():
            continue
        with torch.autocast(device, dtype=torch.bfloat16):
            h = model.encode(ints.to(device), fl.to(device), seg.to(device), pos.to(device))
        mt = torch.from_numpy(m).to(device)
        fn(h[mt].float(), idx_np[m])


@torch.no_grad()
def _run_rows_bidir(model, store, L, splits, fn, bs, device, part=2_000_000):
    want = np.flatnonzero(np.isin(np.asarray(store.split), list(splits)) & _scored(store))
    model.eval()
    for k in range(0, len(want), part):
        st, ln = row_windows(store, want[k:k + part], L)
        rows = pack(ln, L, np.arange(len(st)))
        for i in range(0, len(rows), bs):
            check_stop()
            r = rows[i:i + bs]
            ints, fl, seg, pos, idx = make_batch(store, st, ln, r, L)
            ends = [(b, e) for b, ch in enumerate(r) for e in np.cumsum([ln[c] for c in ch]) - 1]
            bi, ei = np.array(ends).T
            with torch.autocast(device, dtype=torch.bfloat16):
                h = model.encode(ints.to(device), fl.to(device), seg.to(device), pos.to(device))
            fn(h[torch.from_numpy(bi).to(device), torch.from_numpy(ei).to(device)].float(), idx.numpy()[bi, ei])
