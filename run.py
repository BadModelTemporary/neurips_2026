"""Run simulations and generate manuscript figures."""

import os
import json
import pickle

import numpy as np

from configs import *

from simulations.sweep_cartpole_adaptive import run_adaptive_sweep
from simulations import sweep_cartpole_summary, sweep_cartpole_perturbation
from simulations import sweep_walker_summary, sweep_walker_perturbation
from simulations import sweep_humanoid_balance_summary
from simulations import sweep_lqr_summary
from simulations import sweep_lqr_mismatch_row
from simulations.sweep_grid import run_grid_sweep, DEFAULT_GRIDS, SMOKE_GRIDS
from simulations import diagnostics
from visualization import figures as figs, supplement as sups, compile as comp


def _to_serializable(obj):
    """Recursively convert obj to a JSON-serializable form."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    return repr(obj)


def cache(filename, func, **kwargs):
    """Load cached results from RESULTS_DIR, or run func and save.

    Writes a .meta.json sidecar alongside each pickle recording the kwargs
    and sweep-affecting globals (SEED, N_WORKERS). On subsequent loads,
    warns if the current parameters differ from what produced the cache.
    """
    # Check if cache exists
    path = os.path.join(RESULTS_DIR, filename)
    meta_path = path + '.meta.json'
    current_meta = {
        'kwargs': _to_serializable(kwargs),
        'SEED': SEED,
        'N_WORKERS': N_WORKERS,
    }

    if os.path.exists(path):
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                saved_meta = json.load(f)
            if saved_meta != current_meta:
                print(
                    f"WARNING: cached '{filename}' was generated with different "
                    f"parameters. Delete it or run 'python clean.py --results' to regenerate."
                )
        else:
            print(
                f"WARNING: cached '{filename}' has no metadata sidecar; "
                f"cannot verify freshness. Run 'python clean.py --results' to regenerate."
            )
        with open(path, 'rb') as f:
            data = pickle.load(f)
    else:
        # Run the function to get data
        data = func(**kwargs)

        # Then save the data
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        with open(meta_path, 'w') as f:
            json.dump(current_meta, f, indent=2)

    # Yield results
    return data


def main(
    diagnostics_cartpole=True,
    metagrid_cartpole=True, metagrid_walker=True, metagrid_humanoid_balance=True,
    metagrid_lqr=True,
    adaptive_cartpole=False, adaptive_walker=False,
    adaptive_humanoid_balance=False,
):
    smoke = bool(os.environ.get('SMOKE'))
    grids = SMOKE_GRIDS if smoke else DEFAULT_GRIDS

    if diagnostics_cartpole:
        diagnostics.run_control_quality_probe('cartpole')
        diagnostics.run_timing_model_probe('cartpole')
        diagnostics.run_mismatch_sensitivity_probe('cartpole')

    if metagrid_cartpole:
        g = grids['cartpole']
        cartpole_grid = cache(
            'grid_cartpole.pkl', run_grid_sweep,
            env_name='cartpole', H_values=g['H'], R_values=g['R'],
            mismatch_factors=g['mismatch'], n_reps=g['reps'],
            n_steps=g.get('n_steps', 1000),
            proposal=g.get('proposal'), N=g.get('N'),
            proposal_kwargs=g.get('proposal_kwargs'),
            decision=g.get('decision'),
        )
    else:
        cartpole_grid = None

    if metagrid_walker:
        g = grids['walker']
        walker_grid = cache(
            'grid_walker.pkl', run_grid_sweep,
            env_name='walker', H_values=g['H'], R_values=g['R'],
            mismatch_factors=g['mismatch'], n_reps=g['reps'],
            n_steps=g.get('n_steps', 1000),
        )
    else:
        walker_grid = None

    if metagrid_humanoid_balance:
        g = grids['humanoid_balance']
        humanoid_balance_grid = cache(
            'grid_humanoid_balance.pkl', run_grid_sweep,
            env_name='humanoid_balance', H_values=g['H'], R_values=g['R'],
            mismatch_factors=g['mismatch'], n_reps=g['reps'],
            n_steps=g.get('n_steps', 1000),
        )
    else:
        humanoid_balance_grid = None

    if metagrid_lqr:
        lqr_grid = cache(
            'grid_lqr_mpc_row.pkl', sweep_lqr_mismatch_row.run_sweep,
        )
    else:
        lqr_grid = None

    # Figure 1 compose: load any row whose pickle is on disk so a partial
    # flag run still draws every available row.
    _r = lambda f: os.path.join(RESULTS_DIR, f)
    if cartpole_grid is None and os.path.exists(_r('grid_cartpole.pkl')):
        cartpole_grid = cache('grid_cartpole.pkl', run_grid_sweep)
    if walker_grid is None and os.path.exists(_r('grid_walker.pkl')):
        walker_grid = cache('grid_walker.pkl', run_grid_sweep)
    if humanoid_balance_grid is None and os.path.exists(_r('grid_humanoid_balance.pkl')):
        humanoid_balance_grid = cache('grid_humanoid_balance.pkl', run_grid_sweep)
    if lqr_grid is None and os.path.exists(_r('grid_lqr_mpc_row.pkl')):
        lqr_grid = cache('grid_lqr_mpc_row.pkl', sweep_lqr_mismatch_row.run_sweep)

    if any(g is not None for g in (cartpole_grid, walker_grid, humanoid_balance_grid, lqr_grid)):
        figs.figure_1(cartpole_grid, walker_grid, humanoid_balance_grid,
                      lqr_grid=lqr_grid)
        comp.compile_figure_1()

    cartpole_summary = None
    cartpole_perturbation = None
    if adaptive_cartpole:
        cartpole_summary = cache(
            'summary_cartpole.pkl', sweep_cartpole_summary.run_sweep,
        )
        cartpole_perturbation = cache(
            'perturbation_cartpole.pkl',
            sweep_cartpole_perturbation.run_perturbation_sweep,
        )
        cartpole_adaptive = cache('adaptive_sweep.pkl', run_adaptive_sweep)
        sups.supplement_3(cartpole_adaptive)
        comp.compile_supplement_3()

    walker_summary = None
    walker_perturbation = None
    if adaptive_walker:
        walker_summary = cache(
            'summary_walker.pkl', sweep_walker_summary.run_sweep,
        )
        walker_perturbation = cache(
            'perturbation_walker.pkl',
            sweep_walker_perturbation.run_perturbation_sweep,
        )

    humanoid_balance_summary = None
    if adaptive_humanoid_balance:
        humanoid_balance_summary = cache(
            'summary_humanoid_balance.pkl',
            sweep_humanoid_balance_summary.run_sweep,
        )

    # Figure 2 compose: fires when all available rows are on disk.
    if cartpole_summary is None and os.path.exists(_r('summary_cartpole.pkl')):
        cartpole_summary = cache('summary_cartpole.pkl', sweep_cartpole_summary.run_sweep)
    if walker_summary is None and os.path.exists(_r('summary_walker.pkl')):
        walker_summary = cache('summary_walker.pkl', sweep_walker_summary.run_sweep)
    if humanoid_balance_summary is None and os.path.exists(_r('summary_humanoid_balance.pkl')):
        humanoid_balance_summary = cache(
            'summary_humanoid_balance.pkl',
            sweep_humanoid_balance_summary.run_sweep,
        )

    # LQR theoretical column for figure 2.
    lqr_summary_data = None
    if os.path.exists(_r('summary_lqr.pkl')):
        lqr_summary_data = cache('summary_lqr.pkl', sweep_lqr_summary.run_sweep)

    if any(x is not None for x in (
        lqr_summary_data, cartpole_summary, walker_summary, humanoid_balance_summary,
    )):
        figs.figure_2(
            lqr_summary=lqr_summary_data,
            cartpole_summary=cartpole_summary,
            walker_summary=walker_summary,
            humanoid_summary=humanoid_balance_summary,
        )
        comp.compile_figure_2()

    if any(x is not None for x in (
        cartpole_summary, walker_summary, humanoid_balance_summary,
    )):
        sups.figure_supp_rh_traces(
            cartpole_summary=cartpole_summary,
            walker_summary=walker_summary,
            humanoid_summary=humanoid_balance_summary,
        )
        comp.compile_supplement_rob()

    if cartpole_perturbation is None and os.path.exists(_r('perturbation_cartpole.pkl')):
        cartpole_perturbation = cache('perturbation_cartpole.pkl',
                                      sweep_cartpole_perturbation.run_perturbation_sweep)
    if walker_perturbation is None and os.path.exists(_r('perturbation_walker.pkl')):
        walker_perturbation = cache('perturbation_walker.pkl',
                                    sweep_walker_perturbation.run_perturbation_sweep)
    if cartpole_perturbation is not None and walker_perturbation is not None:
        sups.supplement_4(cartpole_perturbation, walker_perturbation)
        comp.compile_supplement_4()


if __name__ == '__main__':
    main()
