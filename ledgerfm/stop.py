"""Stop/resume support: a job stops cleanly when the file named in LEDGER_STOP exists (no effect if the variable is unset)."""
import os

EXIT_STOPPED = 75


class StopRequested(Exception):
    pass


def stop_requested():
    f = os.environ.get("LEDGER_STOP")
    return bool(f) and os.path.exists(f)


def check_stop():
    if stop_requested():
        raise StopRequested


def atomic_save(obj, path):
    import torch
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp); os.replace(tmp, path)


def cap_gpu():
    """Leave GPU memory for other programs (LEDGER_GPU_FRAC, e.g. 0.5)."""
    import torch
    frac = os.environ.get("LEDGER_GPU_FRAC")
    if frac and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(frac))
