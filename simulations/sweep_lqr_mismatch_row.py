"""Run the LQR-MPC sweep over the four mismatch cases used in figure 1.

Reuses constants from simulations.sweep_lqr_mpc but defines a parameterized
worker so each (a_hat, b_hat) case runs through the same (H, R) grid. Output
is a single pickle whose schema matches the MuJoCo grid sweeps consumed by
visualization.heatmaps.plot_heatmap_row.

The fixed proposal config is the (env_noise + model_noise, P=3 cubic) cell
identified by sweep_lqr_mpc as the closest analog to the MuJoCo proposal.

Run:
    python -m simulations.sweep_lqr_mismatch_row
"""

import os
import pickle

import numpy as np

from configs import RESULTS_DIR, SEED
from agents.lqr import make_lqr_mpc
from simulations.simulation import run_pool
from simulations.sweep_lqr_mpc import (
    H_VALUES, R_VALUES, N_STEPS, N_REPS, N_SAMPLES, SIGMA,
    MODEL_NOISE, ENV_NOISE,
    DIVERGENCE_THRESHOLD, DIVERGED_COST_RATE,
    A_TRUE, B_TRUE, Q_COST, R_COST,
)
from simulations.simulate_LQR_mismatch_regions import EIGEN_CASES


# Proposal style fixed to (P=3 cubic) so the row mirrors MuJoCo proposal
P_SETTING = 3
INTERP    = 'cubic'

OUTPUT_FNAME = 'grid_lqr_mpc_row.pkl'


def _cell_worker(args):
    """Run one (H, R, mismatch_idx, seed) episode, return cost rate.

    Mismatch is parameterized by index into EIGEN_CASES rather than an
    (a_hat, b_hat) pair to keep the args tuple compact for run_pool. The
    divergence early-stop convention matches sweep_lqr_mpc._cell_worker.
    """
    H, R_int, mis_idx, seed = args
    a_hat, b_hat = EIGEN_CASES[mis_idx]

    np.random.seed(seed)
    rng = np.random.RandomState(seed + 1)
    initial_state = np.array([rng.uniform(-0.1, 0.1)])

    agent, env = make_lqr_mpc(
        a=A_TRUE, b=B_TRUE, q=Q_COST, r=R_COST,
        a_hat=a_hat, b_hat=b_hat,
        horizon=H, recompute_interval=R_int,
        n_samples=N_SAMPLES, P=P_SETTING, interp=INTERP,
        sigma=SIGMA, dt=1.0,
        env_noise_std=ENV_NOISE, model_noise_std=MODEL_NOISE,
        initial_state=initial_state, seed=seed,
    )

    total_cost = 0.0
    for _ in range(N_STEPS):
        action = agent.interact(env.state, env.cost)
        env.step(action)
        step_cost = float(env.cost)
        diverged = (not np.isfinite(step_cost)
                    or np.abs(env.state).max() > DIVERGENCE_THRESHOLD)
        if diverged:
            return H, R_int, mis_idx, seed, DIVERGED_COST_RATE
        total_cost += step_cost

    return H, R_int, mis_idx, seed, total_cost / N_STEPS


def run_sweep():
    """Run all (mismatch x H x R x rep) jobs and aggregate to a single dict."""
    rng = np.random.RandomState(SEED)
    seeds = rng.randint(0, 2**31, size=N_REPS).astype(int)

    args_list = [
        (H, R_int, mis_idx, int(seeds[i]))
        for mis_idx in range(len(EIGEN_CASES))
        for H in H_VALUES
        for R_int in R_VALUES if R_int <= H
        for i in range(N_REPS)
    ]
    print(f"LQR-MPC mismatch-row sweep: {len(args_list)} jobs")
    raw = run_pool(_cell_worker, args_list)

    # Aggregate raw results into per-(mismatch, H, R, rep) array
    n_M, n_H, n_R = len(EIGEN_CASES), len(H_VALUES), len(R_VALUES)
    all_costs = np.full((n_M, n_H, n_R, N_REPS), np.nan)

    H_lookup = {h: i for i, h in enumerate(H_VALUES)}
    R_lookup = {r: j for j, r in enumerate(R_VALUES)}
    seed_lookup = {int(s): k for k, s in enumerate(seeds)}

    for H, R_int, mis_idx, seed, cr in raw:
        i = H_lookup[H]
        j = R_lookup[R_int]
        k = seed_lookup[seed]
        all_costs[mis_idx, i, j, k] = cr

    mean_cost = np.nanmean(all_costs, axis=-1)
    sem_cost  = np.nanstd(all_costs, axis=-1) / np.sqrt(N_REPS)

    return {
        'env': 'lqr_scalar',
        'H_values': np.array(H_VALUES, dtype=int),
        'R_values': np.array(R_VALUES, dtype=int),
        # mismatch_factors holds a_hat values; b_hat is co-varied per case.
        # plot_heatmap_row uses index 0 as the matched-model reference, which
        # corresponds to EIGEN_CASES[0] = (a_true, b_true).
        'mismatch_factors': [float(a) for (a, _) in EIGEN_CASES],
        'eigen_cases':      [(float(a), float(b)) for (a, b) in EIGEN_CASES],
        'dt': 1.0,
        'mean_cost': mean_cost,
        'sem_cost':  sem_cost,
        'all_costs': all_costs,
        'params': {
            'a_true': A_TRUE, 'b_true': B_TRUE,
            'q': Q_COST, 'r': R_COST,
            'env_noise_std':   ENV_NOISE,
            'model_noise_std': MODEL_NOISE,
            'P':               P_SETTING,
            'interp':          INTERP,
            'N':               N_SAMPLES,
            'sigma':           SIGMA,
            'n_steps':         N_STEPS,
            'n_reps':          N_REPS,
            'seed':            SEED,
        },
    }


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    result = run_sweep()
    out_path = os.path.join(RESULTS_DIR, OUTPUT_FNAME)
    with open(out_path, 'wb') as f:
        pickle.dump(result, f)
    print(f"  saved {out_path}")


if __name__ == '__main__':
    main()
