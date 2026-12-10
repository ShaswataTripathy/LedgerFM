"""Stop-and-go runner for the v0.2 GPU jobs. One job at a time; every job resumes where it stopped.

  python build/run_v02.py go       start / continue the queue (runs until done or stopped)
  python build/run_v02.py stop     save, exit, and free the GPU
  python build/run_v02.py status   progress
Uses the GPU fully while running. It also stops by itself when CS2 starts. When RAM runs low it saves, exits the job,
waits for free memory and then continues the same job.
"""
import ctypes, json, os, pathlib, re, subprocess, sys, time

sys.stdout.reconfigure(encoding="utf-8")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN = ROOT / "run"; RUN.mkdir(exist_ok=True)
STOP, PID, LOGS = RUN / "STOP", RUN / "runner.pid", ROOT / "logs/v02"
LOGS.mkdir(parents=True, exist_ok=True)
STEPS = 25000
SETS6 = "aml_hi_small,aml_li_small,aml_hi_medium,aml_li_medium,ibm_card,sparkov"
PRE = {  # run name -> extra pretraining flags
    "a1_both_s0": [], "a2_masked": ["--objective", "masked"], "a3_next": ["--objective", "next"],
    "a4_fix": ["--mask-fix"], "a5_bidir": ["--objective", "masked", "--attn", "bidir"], "a1_both_s1": ["--seed", "1"],
}
LOG = ROOT / "results/finetune_v02.jsonl"


def jobs():
    out = [dict(id=f"pre_{r}", kind="pre", run=r, cmd=["models/pretrain.py", "--run", r, "--sets", SETS6, "--steps", str(STEPS), "--bs", "128"] + x)
           for r, x in PRE.items()]

    def ft(init, ds, lf, extra=(), name=""):
        tag = f"{ds}__{name or init}{'' if lf == 1 else f'_lf{lf}'}"
        ck = "scratch" if init == "scratch" else f"checkpoints/{init}/last.pt"
        c = ["models/finetune.py", "--ds", ds, "--init", ck, "--label-frac", str(lf), "--val-label-frac", str(lf),
             "--tag", tag, "--log", "finetune_v02", *extra]
        out.append(dict(id=f"ft_{tag}", kind="ft", tag=tag, cmd=c))
    causal = ["--attn", "causal"]
    for group in (["sparkov", "aml_hi_large"], ["aml_hi_medium", "aml_li_medium"]):
        for lf in (1.0, 0.1):
            for ds in group:
                for r in PRE:
                    ft(r, ds, lf, causal)
                ft("scratch", ds, lf)
                if group[0] == "sparkov":  # A6: bidirectional scoring, screened on two sets first
                    ft("a5_bidir", ds, lf, ["--attn", "bidir"], name="a6_bidir")
        for ds in group:
            for r in PRE:
                ft(r, ds, 1.0, causal + ["--freeze"], name=r + "_frz")
    # ---- phase 2 (B4/B5): merged in+out ledgers, per account (__mrg) and per owner (__own); base = A1 (v0.1 recipe)
    AML4 = "aml_hi_small,aml_li_small,aml_hi_medium,aml_li_medium"
    for run, sfx in (("b4_mrg", "__mrg"), ("b5_own", "__own")):
        out.append(dict(id=f"pre_{run}", kind="pre", run=run, cmd=[
            "models/pretrain.py", "--run", run, "--sets", ",".join(d + sfx for d in AML4.split(",")), "--steps", "8000",
            "--bs", "128", "--lr", "3e-4", "--warmup", "500", "--init", "checkpoints/a1_both_s0/last.pt"]))
    for lf in (1.0, 0.1):
        for ds in AML4.split(","):
            if "small" in ds:  # medium sets already have the plain A1 run from track A
                ft("a1_both_s0", ds, lf, causal)
                ft("a1_both_s0", ds + "__mrg", lf, causal, name="b4_direct")  # merged input, no merged pretraining
            ft("b4_mrg", ds + "__mrg", lf, causal, name="b4_mrg")
            ft("b5_own", ds + "__own", lf, causal, name="b5_own")
    # ---- phase 3: seeds 1 and 2 (fine-tune seed = label-subset seed) for the close calls. Seed 0 = runs above.
    # A: A1 control + top two by seed-0 val (a3_next, a4_fix). B: base vs merged/owner ledgers.
    def fts(init, ds, lf, s, extra=(), name=""):
        tag = f"{ds}__{name or init}{'' if lf == 1 else f'_lf{lf}'}_s{s}"
        c = ["models/finetune.py", "--ds", ds, "--init", f"checkpoints/{init}/last.pt", "--label-frac", str(lf),
             "--val-label-frac", str(lf), "--seed", str(s), "--tag", tag, "--log", "finetune_v02", *extra]
        out.append(dict(id=f"ft_{tag}", kind="ft", tag=tag, cmd=c))
    for s in (1, 2):
        for lf in (0.1, 1.0):
            for ds in ("sparkov", "aml_hi_large", "aml_hi_medium", "aml_li_medium"):
                for r in ("a1_both_s0", "a3_next", "a4_fix"):
                    fts(r, ds, lf, s, causal)
    for s in (1, 2):
        for lf in (0.1, 1.0):
            for ds in AML4.split(","):
                if "small" in ds:
                    fts("a1_both_s0", ds, lf, s, causal)
                    fts("a1_both_s0", ds + "__mrg", lf, s, causal, name="b4_direct")
                fts("b4_mrg", ds + "__mrg", lf, s, causal, name="b4_mrg")
                fts("b5_own", ds + "__own", lf, s, causal, name="b5_own")
    # ---- phase 4: track C screen (seed 0) on the A winner (a1_both_s0 = v0.1 recipe; B ships as an option).
    # c0 = plain fine-tune (lf 0.1 already exists), c1 frozen + logistic head, c2 top-2 layers at a low lr,
    # c3 full fine-tune + tabular velocity branch. Sparkov first so code errors show up early.
    C = {"c1_lin": ["--freeze", "--linear-head"], "c2_top2": ["--train-top", "2", "--lr", "5e-5"], "c3_tab": ["--tab", "base"]}
    for group in (["sparkov"], ["aml_hi_large", "aml_hi_medium", "aml_li_medium"]):
        for lf in (0.1, 0.01):
            for ds in group:
                if lf == 0.01:
                    ft("a1_both_s0", ds, lf, causal)
                for name, x in C.items():
                    ft("a1_both_s0", ds, lf, causal + x, name=name)
    # ---- phase 5: seeds 1, 2 for the C screen winner (c2_top2) at 10% and 1%; c1_lin and plain A1 at 1% (close calls).
    for s in (1, 2):
        for lf in (0.1, 0.01):
            for ds in ("sparkov", "aml_hi_large", "aml_hi_medium", "aml_li_medium"):
                fts("a1_both_s0", ds, lf, s, causal + C["c2_top2"], name="c2_top2")
                if lf == 0.01:
                    fts("a1_both_s0", ds, lf, s, causal + C["c1_lin"], name="c1_lin")
                    fts("a1_both_s0", ds, lf, s, causal)
    return out


def ft_done():
    if not LOG.exists():
        return set()
    return {json.loads(l)["tag"] for l in open(LOG, encoding="utf-8") if l.strip()}


def is_done(j, tags):
    if j["kind"] == "ft":
        return j["tag"] in tags
    log = LOGS / f"{j['id']}.log"
    return log.exists() and bool(re.search(r"^DONE$", log.read_text(encoding="utf-8", errors="replace"), re.M))


def alive(pid):
    r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True, text=True)
    return f'"{pid}"' in r.stdout and "python" in r.stdout.lower()


def runner_pid():
    try:
        pid = int(PID.read_text())
    except (OSError, ValueError):
        return None
    return pid if alive(pid) else None


LOW_GB, OK_GB = 3.0, 7.0  # save and release below LOW; continue after a minute above OK


class _Mem(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in
                ("total", "avail", "total_commit", "avail_commit", "tv", "av", "ext")]


def free_gb():
    """Available memory in GB: the smaller of physical and commit."""
    m = _Mem(); m.len = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return min(m.avail, m.avail_commit) / 2**30


def stop_reason():
    try:
        return STOP.read_text()
    except OSError:
        return ""


def wait_for_memory():
    """True when the queue may continue; False when the user or CS2 wants it stopped."""
    ok = 0
    while ok < 12:
        time.sleep(5)
        if stop_reason() != "low memory":
            return False
        why = must_yield()
        if why:
            STOP.write_text(why); return False
        ok = ok + 1 if free_gb() > OK_GB else 0
    STOP.unlink(missing_ok=True)
    return True


def must_yield():
    r = subprocess.run(["tasklist", "/FI", "IMAGENAME eq cs2.exe", "/FO", "CSV", "/NH"], capture_output=True, text=True)
    if "cs2.exe" in r.stdout.lower():
        return "CS2 is running"
    return None


def go():
    if runner_pid():
        print("already running"); return
    why = must_yield()
    if why:
        print(f"not started: {why}"); return
    STOP.unlink(missing_ok=True); PID.write_text(str(os.getpid()))
    env = dict(os.environ, LEDGER_STOP=str(STOP), PYTHONIOENCODING="utf-8")
    fails = 0
    try:
        todo = jobs(); k = 0
        while k < len(todo) and not STOP.exists():
            j = todo[k]
            if is_done(j, ft_done()):
                k += 1; continue
            print(f"[{time.strftime('%d %b %H:%M')}] {j['id']}", flush=True)
            with open(LOGS / f"{j['id']}.log", "a", encoding="utf-8") as lg:
                p = subprocess.Popen([sys.executable, "-u", *j["cmd"]], cwd=ROOT, env=env, stdout=lg, stderr=subprocess.STDOUT)
                while p.poll() is None:
                    time.sleep(3)
                    if not STOP.exists():
                        why = must_yield() or ("low memory" if free_gb() < LOW_GB else None)
                        if why:
                            STOP.write_text(why); print(f"auto-stop: {why} ({free_gb():.1f} GB free)", flush=True)
            if p.returncode == 75:
                if stop_reason() == "low memory" and wait_for_memory():
                    print(f"memory is back ({free_gb():.1f} GB free), continuing", flush=True); continue
                break
            if p.returncode != 0:
                fails += 1; print(f"  FAILED ({p.returncode}), see logs/v02/{j['id']}.log", flush=True)
                if fails >= 3:
                    print("three failures, giving up", flush=True); return
            k += 1
        print("STOPPED" if STOP.exists() else "QUEUE_END", flush=True)
    finally:
        PID.unlink(missing_ok=True)


def stop():
    if not runner_pid():
        print("not running"); return
    STOP.write_text("user"); t0 = time.time()
    while runner_pid() and time.time() - t0 < 180:
        time.sleep(1)
    print("still stopping after 180 s" if runner_pid() else f"stopped in {time.time() - t0:.0f} s; GPU released")


def status():
    tags, js = ft_done(), jobs()
    d = [is_done(j, tags) for j in js]
    print(f"runner: {'RUNNING' if runner_pid() else 'stopped'}   jobs done: {sum(d)}/{len(js)} "
          f"(pretraining {sum(x for x, j in zip(d, js) if j['kind'] == 'pre')}/{len(PRE)})")
    nxt = next((j for x, j in zip(d, js) if not x), None)
    if nxt:
        log = LOGS / f"{nxt['id']}.log"
        last = [l for l in log.read_text(encoding="utf-8", errors="replace").splitlines() if "step" in l][-1:] if log.exists() else []
        print(f"current/next: {nxt['id']}  {last[0].strip() if last else '(not started)'}")


if __name__ == "__main__":
    {"go": go, "stop": stop, "status": status}[sys.argv[1]]()
