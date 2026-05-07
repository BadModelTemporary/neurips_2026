"""Wall-time estimates for the sweeps that back each manuscript figure.

Run from the repo root:

    python scripts/estimate_sweep_times.py             # use hardcoded estimates
    python scripts/estimate_sweep_times.py --probe     # measure live via one cell each

For each sweep producing a pickle in data/results/, prints:
- job count (read from the sweep module's own constants),
- per-job seconds (hardcoded estimate or live-probed; source noted),
- wall-clock estimate at the local N_WORKERS,
- which figure(s) the pickle backs.

The job-count column is exact: it imports each sweep module and reads its
constants, so it tracks code changes.

Per-job seconds:
- without --probe: hardcoded values from PER_JOB_SECONDS, sources noted inline.
- with --probe: each sweep's worker is invoked once on a representative cell
  and the wall time of that call is used as the per-CPU job time.

Empirical anchor (refresh as you collect new data):

    sweep_lqr_mismatch_row : 12,480 jobs / 236 s wall / 18 workers
                             -> 0.34 s per CPU-bound job

The MuJoCo values are estimates and should be refreshed via --probe.
"""

import argparse
import os
import sys
import time

# Allow `python scripts/estimate_sweep_times.py` to import from repo root
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from configs import N_WORKERS


# Per-CPU-job seconds. Wall time is njobs * per_job_s / n_workers.
# Source tags:
#   measured:  observed in a recent end-to-end run; provenance in inline comment
#   estimated: back-of-envelope from per-step cost; replace once measured
PER_JOB_SECONDS = {
    # LQR (scalar, single-threaded NumPy)
    'lqr_mpc':                     0.34,  # measured: 236 s / 12,480 jobs / 18 workers
    'lqr_mismatch_row':            0.34,  # same hardware path as above
    'lqr_summary':                 0.10,  # estimated: 100-step eps, H<=15
    'lqr_midswitch':               0.10,  # estimated: 200-step eps, H<=15

    # Fig-2 grid sweeps (Fig 1 backbone; n_steps + planning at H up to 170)
    'grid_cartpole':               5.0,   # estimated: 400 steps, planner H<=170
    'grid_walker':                20.0,   # estimated: 800 steps, bigger DOF
    'grid_humanoid_balance':      15.0,   # estimated: 300 steps, 27-DOF body

    # Fig-3 row B (summary). White-star init, 2-condition view post #223.
    'cartpole_summary':           10.0,   # estimated: 400 steps, H=44, R=3
    'walker_summary':             25.0,   # estimated: 800 steps, H=67, R=7
    'humanoid_balance_summary':   18.0,   # estimated: 300 steps, H=85, R=8

    # Fig-3 row C (midswitch). Same algorithm config as row B post #224.
    'cartpole_midswitch':         10.0,
    'walker_midswitch':           25.0,
    'humanoid_balance_midswitch': 18.0,

    # Supplement (perturbation row)
    'cartpole_perturbation':      10.0,
    'walker_perturbation':        25.0,
}


# ---------- per-sweep job-count functions ----------
# Each returns the integer job count for one full run, by importing the
# sweep module and reading its constants. This keeps the estimator in sync
# with code changes without duplicating constants.

def _count_lqr_mismatch_row():
    from simulations.sweep_lqr_mismatch_row import (
        H_VALUES, R_VALUES, N_REPS, EIGEN_CASES,
    )
    cells = sum(min(H, len(R_VALUES)) for H in H_VALUES)
    return len(EIGEN_CASES) * cells * N_REPS


def _count_lqr_mpc_diagnostic():
    from simulations.sweep_lqr_mpc import (
        H_VALUES, R_VALUES, N_REPS, MECHANISMS, P_CONFIGS,
    )
    cells = sum(min(H, len(R_VALUES)) for H in H_VALUES)
    return len(MECHANISMS) * len(P_CONFIGS) * cells * N_REPS


def _count_lqr_summary():
    from simulations.sweep_lqr_summary import CONDITIONS, MISMATCHES, N_EPISODES
    return len(CONDITIONS) * len(MISMATCHES) * N_EPISODES


def _count_lqr_midswitch():
    from simulations.sweep_lqr_midswitch import CONDITIONS, POST_FACTORS, N_EPISODES
    return len(CONDITIONS) * len(POST_FACTORS) * N_EPISODES


def _count_grid(env):
    """Count jobs for a Fig-2 grid sweep."""
    from simulations.sweep_grid import DEFAULT_GRIDS
    cfg = DEFAULT_GRIDS[env]
    cells = sum(min(H, len(cfg['R'])) if H <= len(cfg['R']) else len(cfg['R'])
                for H in cfg['H'])
    return len(cfg['mismatch']) * cells * cfg['reps']


def _count_summary(module_name):
    mod = __import__(f'simulations.{module_name}', fromlist=['*'])
    return len(mod.CONDITIONS) * len(mod.MISMATCHES) * mod.N_EPISODES


def _count_midswitch(module_name):
    mod = __import__(f'simulations.{module_name}', fromlist=['*'])
    return len(mod.CONDITIONS) * len(mod.POST_FACTORS) * mod.N_EPISODES


def _count_perturbation(module_name):
    mod = __import__(f'simulations.{module_name}', fromlist=['*'])
    return len(mod.CONDITIONS) * mod.N_EPISODES


# ---------- probes: measure one representative cell per sweep ----------
# Each probe runs ONE worker call on a representative cell, but with a
# truncated mini-episode (MINI_STEPS) instead of the full N_STEPS used in
# real sweeps. The measurement is then linearly scaled by full / mini to
# give the per-CPU job time. This keeps total probe time to ~30 s rather
# than the ~5 min a full-episode probe per sweep would require.
#
# Caveats:
#   - A single sample is noisy; per-step variation (warmup, occasional
#     planning re-init) puts ±20% uncertainty on the scaled estimate.
#   - MuJoCo workers pay model-init cost on first call. Under
#     multiprocessing.Pool that amortizes over maxtasksperchild=20 jobs,
#     so the probe overestimates real per-job cost slightly.

MINI_STEPS = 30  # truncated episode length for the probe


def _time(fn, *a, **kw):
    t0 = time.perf_counter()
    fn(*a, **kw)
    return time.perf_counter() - t0


def _scaled_probe(module, attr, mini, worker, args):
    """Run worker(args) with module.attr temporarily set to mini, return
    elapsed wall time scaled to the original module.attr.
    """
    full = getattr(module, attr)
    setattr(module, attr, mini)
    try:
        elapsed = _time(worker, args)
    finally:
        setattr(module, attr, full)
    return elapsed * full / mini


def _probe_lqr_mismatch_row():
    # Short enough to run in full
    from simulations.sweep_lqr_mismatch_row import _cell_worker
    return _time(_cell_worker, (8, 2, 1, 0))


def _probe_lqr_mpc_diagnostic():
    from simulations.sweep_lqr_mpc import _cell_worker
    return _time(_cell_worker, (8, 2, 0.05, 0.05, 3, 'cubic', 0))


def _probe_lqr_summary():
    import simulations.sweep_lqr_summary as ls
    return _scaled_probe(ls, 'N_STEPS', MINI_STEPS, ls._worker,
                         ('Adaptive', 1.25, 2, True, ls.MISMATCH_A, 0))


def _probe_lqr_midswitch():
    import simulations.sweep_lqr_midswitch as lm
    return _scaled_probe(lm, 'N_STEPS', MINI_STEPS, lm._midswitch_worker,
                         ('Adaptive', 2, True, 1.2, 0))


def _probe_cartpole_summary():
    import simulations.sweep_cartpole_adaptive as ca
    return _scaled_probe(ca, 'N_STEPS', MINI_STEPS, ca._adaptive_worker,
                         ('Adaptive', 1.5, 3, True, 0.05, 1.3, 'TheoryStepAdaptation'))


def _probe_walker_summary():
    # Walker arg order: (label, mismatch, recompute, adaptive, seed, mismatch_a, adapt_class)
    import simulations.sweep_walker_adaptive as wa
    return _scaled_probe(wa, 'N_STEPS', MINI_STEPS, wa._adaptive_worker,
                         ('Adaptive', 1.6, 7, True, 0, 1.5, 'TheoryStepAdaptation'))


def _probe_humanoid_balance_summary():
    import simulations.sweep_humanoid_balance_adaptive as ha
    return _scaled_probe(ha, 'N_STEPS', MINI_STEPS, ha._adaptive_worker,
                         ('Adaptive', 1.2, 8, True, 0, 1.2, 'TheoryStepAdaptation'))


def _probe_cartpole_midswitch():
    import simulations.sweep_cartpole_midswitch as cm
    return _scaled_probe(cm, 'N_STEPS', MINI_STEPS, cm._midswitch_worker,
                         ('Adaptive', 3, True, 0.05, 1.5))


def _probe_walker_midswitch():
    import simulations.sweep_walker_midswitch as wm
    return _scaled_probe(wm, 'N_STEPS', MINI_STEPS, wm._midswitch_worker,
                         ('Adaptive', 7, True, 1.5, 0))


def _probe_humanoid_balance_midswitch():
    import simulations.sweep_humanoid_balance_midswitch as hm
    return _scaled_probe(hm, 'N_STEPS', MINI_STEPS, hm._midswitch_worker,
                         ('Adaptive', 8, True, 1.2, 0))


def _probe_cartpole_perturbation():
    import simulations.sweep_cartpole_perturbation as cp
    return _scaled_probe(cp, 'N_STEPS', MINI_STEPS, cp._perturbation_worker,
                         ('Adaptive', 4, True, 0.05))


def _probe_walker_perturbation():
    import simulations.sweep_walker_perturbation as wp
    return _scaled_probe(wp, 'N_STEPS', MINI_STEPS, wp._perturbation_worker,
                         ('Adaptive', 7, True, 0))


def _probe_grid(env, full_n_steps, H):
    """Grid probe: build a single cfg dict with mini n_steps, scale to full."""
    from simulations.sweep_grid import _run_episode_worker
    cfg = dict(
        env_name=env, H=H, R=3, factor=1.5, n_steps=MINI_STEPS, seed=0,
        rep=0, _fi=0, _hi=0, _ri=0, repo_root=_REPO_ROOT,
    )
    elapsed = _time(_run_episode_worker, cfg)
    return elapsed * full_n_steps / MINI_STEPS


def _probe_grid_cartpole():        return _probe_grid('cartpole',         400, 64)
def _probe_grid_walker():          return _probe_grid('walker',           800, 67)
def _probe_grid_humanoid_balance(): return _probe_grid('humanoid_balance', 300, 50)


PROBES = {
    'lqr_mpc':                     _probe_lqr_mpc_diagnostic,
    'lqr_mismatch_row':            _probe_lqr_mismatch_row,
    'lqr_summary':                 _probe_lqr_summary,
    'lqr_midswitch':               _probe_lqr_midswitch,
    'grid_cartpole':               _probe_grid_cartpole,
    'grid_walker':                 _probe_grid_walker,
    'grid_humanoid_balance':       _probe_grid_humanoid_balance,
    'cartpole_summary':            _probe_cartpole_summary,
    'walker_summary':              _probe_walker_summary,
    'humanoid_balance_summary':    _probe_humanoid_balance_summary,
    'cartpole_midswitch':          _probe_cartpole_midswitch,
    'walker_midswitch':            _probe_walker_midswitch,
    'humanoid_balance_midswitch':  _probe_humanoid_balance_midswitch,
    'cartpole_perturbation':       _probe_cartpole_perturbation,
    'walker_perturbation':         _probe_walker_perturbation,
}


# ---------- sweep registry ----------
# Order: by figure dependency, then alphabetic within a figure.

SWEEPS = [
    # Fig 1 main: MuJoCo grid sweeps + LQR mismatch row (new)
    dict(pickle='grid_lqr_mpc_row.pkl', figures=['fig2 (LQR row A)'],
         per_job_key='lqr_mismatch_row', n_jobs_fn=_count_lqr_mismatch_row),
    dict(pickle='grid_cartpole.pkl', figures=['fig2 (row B)'],
         per_job_key='grid_cartpole',
         n_jobs_fn=lambda: _count_grid('cartpole')),
    dict(pickle='grid_walker.pkl', figures=['fig2 (row C)'],
         per_job_key='grid_walker',
         n_jobs_fn=lambda: _count_grid('walker')),
    dict(pickle='grid_humanoid_balance.pkl', figures=['fig2 (row D)'],
         per_job_key='grid_humanoid_balance',
         n_jobs_fn=lambda: _count_grid('humanoid_balance')),

    # Fig 2 row A (theoretical column): scalar LQR
    dict(pickle='summary_lqr.pkl', figures=['fig3 row B col A'],
         per_job_key='lqr_summary', n_jobs_fn=_count_lqr_summary),
    dict(pickle='midswitch_lqr.pkl', figures=['fig3 row C col A'],
         per_job_key='lqr_midswitch', n_jobs_fn=_count_lqr_midswitch),

    # Fig 2 row B (cost-vs-mismatch summary, MuJoCo envs)
    dict(pickle='summary_cartpole.pkl', figures=['fig3 row B col B'],
         per_job_key='cartpole_summary',
         n_jobs_fn=lambda: _count_summary('sweep_cartpole_summary')),
    dict(pickle='summary_walker.pkl', figures=['fig3 row B col C'],
         per_job_key='walker_summary',
         n_jobs_fn=lambda: _count_summary('sweep_walker_summary')),
    dict(pickle='summary_humanoid_balance.pkl', figures=['fig3 row B col D'],
         per_job_key='humanoid_balance_summary',
         n_jobs_fn=lambda: _count_summary('sweep_humanoid_balance_summary')),

    # Fig 2 row C (mid-switch, MuJoCo envs)
    dict(pickle='midswitch_cartpole.pkl', figures=['fig3 row C col B'],
         per_job_key='cartpole_midswitch',
         n_jobs_fn=lambda: _count_midswitch('sweep_cartpole_midswitch')),
    dict(pickle='midswitch_walker.pkl', figures=['fig3 row C col C'],
         per_job_key='walker_midswitch',
         n_jobs_fn=lambda: _count_midswitch('sweep_walker_midswitch')),
    dict(pickle='midswitch_humanoid_balance.pkl', figures=['fig3 row C col D'],
         per_job_key='humanoid_balance_midswitch',
         n_jobs_fn=lambda: _count_midswitch('sweep_humanoid_balance_midswitch')),

    # Supplement: perturbation
    dict(pickle='perturbation_cartpole.pkl', figures=['supp 4'],
         per_job_key='cartpole_perturbation',
         n_jobs_fn=lambda: _count_perturbation('sweep_cartpole_perturbation')),
    dict(pickle='perturbation_walker.pkl', figures=['supp 4'],
         per_job_key='walker_perturbation',
         n_jobs_fn=lambda: _count_perturbation('sweep_walker_perturbation')),

    # Diagnostic (mechanism scan): not in the manuscript but reused as a probe
    dict(pickle='grid_lqr_*_mechanism.pkl (6 files)',
         figures=['diagnostic only'],
         per_job_key='lqr_mpc', n_jobs_fn=_count_lqr_mpc_diagnostic),
]


# ---------- formatting ----------

def _fmt_time(seconds):
    if seconds < 90:
        return f'{seconds:.0f} s'
    if seconds < 5400:
        return f'{seconds/60:.1f} min'
    return f'{seconds/3600:.1f} h'


def _fmt_jobs(n):
    return f'{n:>9,d}'


def _resources_path(pickle_name):
    """data/results/path; tolerates the wildcard entry."""
    if '*' in pickle_name:
        return None
    return os.path.join('data', 'results', pickle_name)


def _measure_per_job(probe_keys):
    """Run each probe once and return a {per_job_key: seconds} dict.

    Probes are slow when MuJoCo is involved; this prints a per-probe line as
    it goes so progress is visible.
    """
    measured = {}
    print('Probing live per-job times (one cell each, may take several minutes):')
    for key in probe_keys:
        probe = PROBES.get(key)
        if probe is None:
            continue
        try:
            secs = probe()
        except Exception as exc:
            print(f'  {key:<32} FAILED: {exc!r}')
            continue
        measured[key] = secs
        print(f'  {key:<32} {secs:>7.2f}s')
    print()
    return measured


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', action='store_true',
                        help='Measure per-job times live by running one cell of each sweep')
    args = parser.parse_args()

    per_job = dict(PER_JOB_SECONDS)
    source = {k: 'hardcoded' for k in per_job}
    if args.probe:
        keys = sorted({entry['per_job_key'] for entry in SWEEPS})
        measured = _measure_per_job(keys)
        per_job.update(measured)
        for k in measured:
            source[k] = 'probed'

    print(f'Wall-time estimates at N_WORKERS={N_WORKERS}')
    print('=' * 92)
    print(f'{"pickle":<38} {"jobs":>9}  {"s/job":>7}  {"src":>7}  '
          f'{"wall":>9}  exists  figure')
    print('-' * 92)

    totals_by_figure = {}
    grand_total = 0.0

    for entry in SWEEPS:
        pickle = entry['pickle']
        n_jobs = entry['n_jobs_fn']()
        per_job_s = per_job[entry['per_job_key']]
        wall_s = n_jobs * per_job_s / N_WORKERS

        path = _resources_path(pickle)
        exists = '  ?' if path is None else ('  Y' if os.path.exists(path) else '  N')
        src = source.get(entry['per_job_key'], 'hardcoded')

        figure_str = ', '.join(entry['figures'])
        print(f'{pickle:<38} {_fmt_jobs(n_jobs)}  {per_job_s:>5.2f}s  '
              f'{src:>7}  {_fmt_time(wall_s):>9}  {exists}     {figure_str}')

        for fig in entry['figures']:
            totals_by_figure[fig] = totals_by_figure.get(fig, 0.0) + wall_s
        grand_total += wall_s

    print('-' * 92)
    print('Per-figure wall totals (sum of dependent sweeps):')
    for fig in sorted(totals_by_figure):
        print(f'  {fig:<28} {_fmt_time(totals_by_figure[fig]):>10}')
    print()
    print(f'Grand total (every sweep, sequential):  {_fmt_time(grand_total)}')
    if not args.probe:
        print(f'Per-job estimates are hardcoded; pass --probe to refresh them '
              f'by running one cell of each sweep.')


if __name__ == '__main__':
    main()
