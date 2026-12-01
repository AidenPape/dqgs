"""Stage 2 of the forcing-recovery -> PySR plan (``plans/forcing-recovery-symbolic-regression.md``,
decisions 5-8): PySR on stage 1's recovered forcing, for one (driver, eta) per call.

The injected error is ``m(x) = 0.1 * g(x) * (E x)``: one unknown number per step, ``0.1 * g(x)``,
times the known 36-vector ``E x`` (``E`` = ``TwinModels.E_full``, from the base model). Each row
gives PySR one target number ``s``, the least-squares multiplier of ``E y`` that best matches the
recovered forcing (5b, 5c), and PySR searches for ``f(y) ~ s`` over the 36 observed variables
``y0`` .. ``y35`` (5d). Right answers: const ``s = 0.1``; theta_a1 ``0.1 * y10``; T_o1
``0.1 * y28``; psi_a1 ``0.1 * y0``.

Per-step rows (5b, 5e): every 100th step of each of the 16 states, 5,120 rows; input the observed
state ``y_n`` at the step's start, target ``s_n = (d_n . E y_n) / |E y_n|^2``, unweighted.
Push rows (5c, 5f): one per section at tau = 320 / 500 / 1000 / 2000 (1,600 / 1,024 / 512 / 256
rows); input ``ybar_k``, the observed states at the section's step starts averaged (the steps
stage 1's ``mbar_k`` averages over), target ``s_k = (p_k . E ybar_k) / |E ybar_k|^2``.

PySR 2.7.3 (``pyproject.toml`` extra ``pysr``) at its defaults (operators ``+ - * /``, maxsize 30,
100 iterations, 31 populations of 27, batching "auto", float32; 6a-6c, 6e, 8b) except
``deterministic=True, parallelism="serial", random_state=0`` (6d). Scored two ways, no threshold
(7a): PySR's pick (``model_selection="best"``), and the smallest formula anywhere in its list of
the right form, ``c * y_i`` with the driver's ``y_i`` after expanding (const: a constant alone),
each with ``c`` and ``|c - 0.1| / 0.1``. One file per search, PySR's own output folder beside it
(7b). Stage 1's files are read, never written.

    python scratch/pysr_forcing_recovery_per_step_and_constant_push_32000_steps.py check_target
    python scratch/pysr_forcing_recovery_per_step_and_constant_push_32000_steps.py check_search <out_dir>
    python scratch/pysr_forcing_recovery_per_step_and_constant_push_32000_steps.py smoke
    python scratch/pysr_forcing_recovery_per_step_and_constant_push_32000_steps.py run T_o1 1e-3
    python scratch/pysr_forcing_recovery_per_step_and_constant_push_32000_steps.py table
"""
import json
import os
import resource
import shutil
import sys
import tempfile
import time

import numpy as np
import sympy

from error_discovery.config import ExperimentConfig, DATA_DIR, RESULTS_DIR
from error_discovery.experiments.driver_window import DRIVERS
from error_discovery.models import TwinModels

MODE = "both"
RUN_DRIVERS = ("const", "theta_a1", "T_o1", "psi_a1")   # stage 1's
ETAS = (0.0, 1e-4, 1e-3)                                # stage 1's
N_STEPS = 32000                                         # stage 1's
N_STATES = 16                                           # stage 1's
EVERY = 100                                             # 5e
TAUS = (320, 500, 1000, 2000)                           # 5f
SEED = 0                                                # 6d
VARS = [f"y{i}" for i in range(36)]                     # 5d
STAGE1_PER_STEP = f"forcing_recovery_per_step_{MODE}"
STAGE1_PUSH = f"forcing_recovery_constant_push_per_section_{MODE}"


def _eta_name(eta):
    return "eta0" if eta == 0 else f"eta{eta:.0e}".replace("e-0", "e-")


def _stage1_path(stem, driver, eta):
    return os.path.join(DATA_DIR, f"{stem}_{driver}_{_eta_name(eta)}_{N_STEPS}_steps.npz")


def _stem(driver, eta, tau=None):
    """7b's names: per-step search when ``tau`` is None, else the push search at ``tau``."""
    if tau is None:
        return (f"pysr_forcing_recovery_per_step_every_{EVERY}th_step_{MODE}_{driver}_"
                f"{_eta_name(eta)}_{N_STEPS}_steps")
    return (f"pysr_forcing_recovery_constant_push_per_section_{MODE}_{driver}_"
            f"{_eta_name(eta)}_tau{tau}_{N_STEPS}_steps")


def _peak_gb():
    """Peak resident memory of this process so far (``ru_maxrss``: bytes on macOS, KB on Linux)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


def right_answer(tw, driver):
    """The driver's variable name (None for const) and its true constant, ``eps * a``."""
    j = np.flatnonzero(DRIVERS[driver])
    assert len(j) == 1, driver                                  # one-term drivers only
    j = int(j[0])
    var = None if j == 0 else VARS[tw.feature_idx[j - 1]]       # features = (1, x[i1], x[i2], x[i3])
    return var, float(tw.c_true[j])


def target(V, Y, E):
    """Least-squares multiplier of ``E y`` for each row: ``s = (v . E y) / |E y|^2`` (5b, 5c)."""
    EY = Y @ E.T
    return np.einsum("ni,ni->n", V, EY) / np.einsum("ni,ni->n", EY, EY)


def per_step_rows(d, y, every=EVERY):
    """Every ``every``-th step of each state: observed state at the step's start, recovered
    ``d`` of that step; plus each row's state and step."""
    n_states, n_steps, ndim = d.shape
    steps = np.arange(0, n_steps, every)
    return (y[:, steps].reshape(-1, ndim), d[:, steps].reshape(-1, ndim),
            np.repeat(np.arange(n_states), len(steps)), np.tile(steps, n_states))


def push_rows(p, y, tau):
    """One row per section: observed states at the section's step starts averaged, the push;
    plus each row's state and section."""
    n_states, K, ndim = p.shape
    ybar = y[:, :-1].reshape(n_states, K, tau, ndim).mean(axis=2)
    return (ybar.reshape(-1, ndim), p.reshape(-1, ndim),
            np.repeat(np.arange(n_states), K), np.tile(np.arange(K), n_states))


def right_form(expr, var):
    """``(True, c)`` if ``expr`` expands to ``c * var`` (``var`` None: a constant alone), else
    ``(False, nan)``."""
    expr = sympy.expand(sympy.sympify(expr))
    if var is None:
        return (True, float(expr)) if not expr.free_symbols else (False, np.nan)
    v = sympy.Symbol(var)
    if expr.free_symbols != {v}:
        return False, np.nan
    c = sympy.diff(expr, v)
    if c.free_symbols or sympy.expand(expr - c * v) != 0:
        return False, np.nan
    return True, float(c)


def score(model, var, c_true):
    """7a: PySR's pick, and the smallest right-form formula anywhere in its list."""
    eqs = model.equations_
    best = model.get_best()
    pick_ok, pick_c = right_form(best["sympy_format"], var)
    forms = [right_form(e, var) for e in eqs["sympy_format"]]
    hits = [i for i, (ok, _) in enumerate(forms) if ok]
    i = min(hits, key=lambda h: eqs["complexity"].iloc[h]) if hits else None
    list_c = forms[i][1] if hits else np.nan
    return dict(
        complexity=eqs["complexity"].to_numpy(), loss=eqs["loss"].to_numpy(),
        score=eqs["score"].to_numpy(), equation=eqs["equation"].to_numpy().astype(str),
        pick_equation=str(best["equation"]), pick_complexity=int(best["complexity"]),
        pick_loss=float(best["loss"]), pick_right_form=pick_ok, pick_c=pick_c,
        pick_rel_err=abs(pick_c - c_true) / c_true,
        list_right_form=bool(hits), list_c=list_c, list_rel_err=abs(list_c - c_true) / c_true,
        list_complexity=int(eqs["complexity"].iloc[i]) if hits else -1,
        list_equation=str(eqs["equation"].iloc[i]) if hits else "")


def search(Y, V, E, out_dir, run_id):
    """One PySR search on rows (``Y``, ``s`` from ``V``): agreed settings, PySR's output folder
    ``out_dir/run_id``. Returns the fitted model, ``s`` and the search's wall time."""
    from pysr import PySRRegressor
    s = target(V, Y, E)
    model = PySRRegressor(deterministic=True, parallelism="serial", random_state=SEED,
                          output_directory=out_dir, run_id=run_id, progress=False, verbosity=0)
    t0 = time.time()
    model.fit(Y, s, variable_names=VARS)
    return model, s, time.time() - t0


def one_search(tw, driver, eta, tau, Y, V, state, where, out_dir, run_id, path, tag):
    """Search, score, print one line, save the 7b file to ``path`` (None: not saved)."""
    import pysr
    from juliacall import Main as jl
    var, c_true = right_answer(tw, driver)
    model, s, sec = search(Y, V, np.asarray(tw.E_full), out_dir, run_id)
    r = score(model, var, c_true)
    print(f"{tag} {len(s):5d} rows  {sec:7.1f} s  pick [{r['pick_complexity']:2d}] "
          f"{r['pick_equation']}  right form {r['pick_right_form']} c {r['pick_c']:.4g} "
          f"rel err {r['pick_rel_err']:.3e} | list: right form {r['list_right_form']} "
          f"[{r['list_complexity']}] c {r['list_c']:.4g} rel err {r['list_rel_err']:.3e}  "
          f"peak RSS {_peak_gb():.2f} GB", flush=True)
    if path is not None:
        settings = {k: repr(v) for k, v in model.get_params().items()}
        np.savez(path, **r, rows_y=Y, rows_s=s, rows_state=state, rows_step_or_section=where,
                 data="per_step" if tau is None else "push", every_steps=EVERY if tau is None else 0,
                 tau_steps=0 if tau is None else tau, driver=driver, eta=eta,
                 g_coeffs=np.asarray(DRIVERS[driver], dtype=float),
                 right_variable="none" if var is None else var, c_true=c_true,
                 settings=json.dumps(settings), pysr_version=pysr.__version__,
                 julia_version=str(jl.seval("string(VERSION)")), seconds=sec,
                 pysr_output_folder=os.path.join(out_dir, run_id))
        print(f"{tag} wrote {path}", flush=True)
    return model, r


def run(driver, eta, taus=TAUS, out_dir=DATA_DIR, save=True, repeat_first=False):
    """The per-step search, then one push search per tau, for one (driver, eta) (8e)."""
    cfg = ExperimentConfig()
    tw = TwinModels(cfg.eps, DRIVERS[driver])
    tag = f"[{driver} {_eta_name(eta)}]"
    s1 = np.load(_stage1_path(STAGE1_PER_STEP, driver, eta))
    assert str(s1["driver"]) == driver and float(s1["eta"]) == eta
    assert int(s1["n_steps"]) == N_STEPS and len(s1["err"]) == N_STATES
    d, y = s1["d"], s1["y"]
    t0 = time.time()
    Y, V, state, step = per_step_rows(d, y)
    stem = _stem(driver, eta)
    runs = 2 if repeat_first else 1
    models = []
    for rep in range(runs):
        run_id = f"{stem}_pysr_outputs" + (f"_repeat{rep}" if repeat_first else "")
        models.append(one_search(tw, driver, eta, None, Y, V, state, step, out_dir, run_id,
                                 os.path.join(out_dir, stem + ".npz") if save else None,
                                 f"{tag} per-step every {EVERY}th step")[0])
    if repeat_first:
        a, b = models[0].equations_, models[1].equations_
        same = (list(a["equation"]) == list(b["equation"])
                and np.array_equal(a["loss"].to_numpy(), b["loss"].to_numpy()))
        print(f"{tag} per-step search run twice: lists identical (equations and losses) {same}",
              flush=True)
    del d

    p_file = np.load(_stage1_path(STAGE1_PUSH, driver, eta))
    assert int(p_file["n_states_done"]) == N_STATES
    assert set(taus) <= set(int(t) for t in p_file["tau_steps"])
    for tau in taus:
        Y, V, state, section = push_rows(p_file[f"push_tau{tau}"], y, tau)
        stem = _stem(driver, eta, tau)
        one_search(tw, driver, eta, tau, Y, V, state, section, out_dir, f"{stem}_pysr_outputs",
                   os.path.join(out_dir, stem + ".npz") if save else None,
                   f"{tag} push tau {tau:4d}")
    print(f"[done] {tag} {time.time() - t0:.1f} s, peak RSS {_peak_gb():.2f} GB", flush=True)


def check_target(n_steps=2000):
    """8f check 1: with the true error ``m`` and true state ``x``, ``s`` must equal
    ``c_true . (1, x[i1], x[i2], x[i3])`` = ``0.1 * g(x)`` to rounding; one state per driver."""
    from forcing_recovery_per_step_and_constant_push_32000_steps import data   # laptop only
    from error_discovery import formfit
    cfg = ExperimentConfig()
    for driver in RUN_DRIVERS:
        tw = TwinModels(cfg.eps, DRIVERS[driver])
        X, _, _, _ = data(tw, cfg, 0.0, n_states=1, n_steps=n_steps)
        x = X[0, :-1]
        m = formfit.err_tendency(tw, x)
        s = target(m, x, np.asarray(tw.E_full))
        i1, i2, i3 = tw.feature_idx
        s_true = np.stack([np.ones(len(x)), x[:, i1], x[:, i2], x[:, i3]], axis=1) @ np.asarray(tw.c_true)
        dev = np.abs(s - s_true)
        print(f"{driver:9s} {len(x)} steps: max |s - 0.1 g(x)| {dev.max():.3e}, "
              f"max relative {np.max(dev / np.abs(s_true)):.3e}, |s| in [{np.abs(s_true).min():.3e}, "
              f"{np.abs(s_true).max():.3e}]", flush=True)


def check_search(out_dir, driver="T_o1", eta=1e-3):
    """8f check 2: one state (``both`` #0), its per-step rows (320), the agreed search run twice,
    7b files written to ``out_dir``; are the two lists identical."""
    from forcing_recovery_per_step_and_constant_push_32000_steps import data, per_step_forcing
    cfg = ExperimentConfig()
    tw = TwinModels(cfg.eps, DRIVERS[driver])
    _, Yobs, _, _ = data(tw, cfg, eta, n_states=1, n_steps=N_STEPS)
    d = per_step_forcing(tw, Yobs[0])[None]
    Y, V, state, step = per_step_rows(d, Yobs)
    t0 = time.time()
    import pysr  # noqa: F401  (Julia start-up, timed alone)
    print(f"import pysr {time.time() - t0:.1f} s", flush=True)
    models = []
    for rep in range(2):
        run_id = f"check_search_repeat{rep}"
        models.append(one_search(tw, driver, eta, None, Y, V, state, step, out_dir, run_id,
                                 os.path.join(out_dir, run_id + ".npz"),
                                 f"[check_search {driver} {_eta_name(eta)} run {rep}]")[0])
    a, b = models[0].equations_, models[1].equations_
    print(f"lists identical (equations and losses): "
          f"{list(a['equation']) == list(b['equation']) and np.array_equal(a['loss'].to_numpy(), b['loss'].to_numpy())}",
          flush=True)


def smoke():
    """8f check 4 (Casper): T_o1 eta 1e-3 from the stage-1 files; per-step search twice, then the
    tau 320 push search; Julia start-up, times, peak memory; outputs in a temporary folder,
    deleted."""
    t0 = time.time()
    import pysr  # noqa: F401
    from juliacall import Main as jl
    print(f"[smoke] import pysr {time.time() - t0:.1f} s, Julia threads "
          f"{jl.seval('Threads.nthreads()')}, peak RSS {_peak_gb():.2f} GB", flush=True)
    tmp = tempfile.mkdtemp()
    try:
        run("T_o1", 1e-3, taus=(320,), out_dir=tmp, save=False, repeat_first=True)
    finally:
        shutil.rmtree(tmp)
    print(f"[smoke] {time.time() - t0:.1f} s wall, peak RSS {_peak_gb():.2f} GB", flush=True)


def table():
    """Every search: rows, PySR's pick and the list's smallest right-form formula, each with c
    and |c - 0.1| / 0.1; to a log."""
    lines = [f"PySR on stage 1's recovered forcing, {N_STEPS} steps, {MODE} states. pick = PySR's "
             f"choice; list = smallest right-form formula anywhere in its list; right form = "
             f"c * (the driver's variable), const: a constant alone.",
             f"{'driver':9s}{'eta':>7s} {'data':12s}{'rows':>6s}  {'pick':40s}{'right':>6s}"
             f"{'c':>11s}{'rel err':>11s}  {'list':>6s}{'size':>5s}{'c':>11s}{'rel err':>11s}"
             f"{'seconds':>9s}"]
    for driver in RUN_DRIVERS:
        for eta in ETAS:
            for tau in (None,) + TAUS:
                r = np.load(os.path.join(DATA_DIR, _stem(driver, eta, tau) + ".npz"))
                lab = f"every {EVERY}th" if tau is None else f"tau {tau}"
                lines.append(
                    f"{driver:9s}{_eta_name(eta)[3:]:>7s} {lab:12s}{len(r['rows_s']):6d}  "
                    f"{str(r['pick_equation'])[:39]:40s}{str(bool(r['pick_right_form'])):>6s}"
                    f"{float(r['pick_c']):11.4g}{float(r['pick_rel_err']):11.3e}  "
                    f"{str(bool(r['list_right_form'])):>6s}{int(r['list_complexity']):5d}"
                    f"{float(r['list_c']):11.4g}{float(r['list_rel_err']):11.3e}"
                    f"{float(r['seconds']):9.1f}")
    print("\n".join(lines))
    with open(os.path.join(RESULTS_DIR, "logs", f"pysr_forcing_recovery_per_step_and_constant_"
                           f"push_per_section_{MODE}_{N_STEPS}_steps_tables.log"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[0] == "check_target":
        check_target()
    elif args[0] == "check_search":
        check_search(args[1])
    elif args[0] == "smoke":
        smoke()
    elif args[0] == "run":
        driver, eta = args[1], float(args[2])
        if driver not in RUN_DRIVERS or eta not in ETAS:
            raise SystemExit(f"run takes a driver in {RUN_DRIVERS} and an eta in {ETAS}")
        run(driver, eta)
    elif args[0] == "table":
        table()
    else:
        raise SystemExit(f"unknown mode {args[0]}")
