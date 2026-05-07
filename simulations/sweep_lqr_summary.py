"""Cost-vs-mismatch summary sweep — scalar LQR column for Figure 2 (rows A, B).

Three controllers across a mismatch grid, all on the scalar LQR system
x_{k+1} = a x_k + b u_k + w_k under the canonical (both_noise, P=3 cubic)
mechanism configuration:

    Fixed (R=1)           — performance ceiling (replan every step)
    Fixed (R=5)           — slow-replan baseline
    Adaptive (R=2 init)   — TheoryStepAdaptation on (recompute, horizon)

Mismatch axis: r = a_true / a_hat with b_hat = b_true. r=1 is matched;
r > 1 means the planner under-estimates a (a_hat < a_true). Each cell
is averaged across n_episodes drawn from independent process-noise
realizations and initial states.

Time-resolved traces (recompute and cumulative cost-rate) are saved at
MISMATCH_A = 1.25, the differentiated regime for the comparison.

Run from worktree root:

    python -m simulations.sweep_lqr_summary
    python -m simulations.sweep_lqr_summary --plot-only
"""
from __future__ import annotations

import argparse
import os
import pickle

import numpy as np

from agents.adaptation import make_adapter
from agents.lqr import make_lqr_mpc
from configs import RESULTS_DIR, SEED
from simulations.simulation import run_pool, run_simulation


# True scalar LQR system and cost. a=1.1 is mildly unstable: per-step growth
# is small enough that even slow-replan controllers stay finite and the
# Adaptive-vs-Fixed gap can accumulate visibly over the episode rather than
# the system blowing up between replans.
A_TRUE, B_TRUE = 1.1, 1.0
Q_COST, R_COST = 1.0, 1.0

# Canonical (both_noise, P=3 cubic) configuration
ENV_NOISE   = 0.05
MODEL_NOISE = 0.05
P_KNOTS     = 3
INTERP      = 'cubic'
SIGMA       = 0.1
N_SAMPLES   = 30

# Episode setup
N_STEPS = 100
DT_LQR  = 1.0
HORIZON = 10

# Recompute intervals per condition
_R_SHORT = 1
_R_LONG  = 5
_R_ADAPT = 2

# Condition definitions for adaptive vs fixed comparison
CONDITIONS = [
    dict(recompute=_R_SHORT, adaptive=False, label='Fixed (R·dt=1.00s)'),
    dict(recompute=_R_LONG,  adaptive=False, label='Fixed (R·dt=5.00s)'),
    dict(recompute=_R_ADAPT, adaptive=True,  label='Adaptive'),
]

# Mismatch grid: r = a_true / a_hat
MISMATCHES = [1.0, 1.15, 1.25, 1.5]
MISMATCH_A = 1.25
N_EPISODES = 30

PKL_NAME = 'summary_lqr.pkl'

# Shared Okabe-Ito palette across all Figure 2 rows: ceiling / no-adapt / adaptive
COND_COLORS = {
    'Fixed (R·dt=1.00s)': '#D55E00',
    'Fixed (R·dt=5.00s)': '#E69F00',
    'Adaptive':           '#0072B2',
}


def _build_adapt_args():
    """Adaptive parameter bounds for the scalar LQR planner.

    max_horizon=15 matches the supplement's ell analysis range; min_horizon=2
    is the smallest meaningful lookahead. max_recompute=8 keeps tau ≤ horizon
    at the lower horizon bound.
    """
    return {
        'adapt_class': 'TheoryStepAdaptation',
        'adapt_params': ('recompute', 'horizon'),
        'adapt_kwargs': {
            'min_recompute': 1,
            'max_recompute': 8,
            'min_horizon':   2,
            'max_horizon':   15,
            'noise_floor_window': 10,
            'a_step': 0.3,
        },
    }


def _worker(args):
    """Run one episode, return summary tagged with condition and mismatch."""
    label, mismatch, recompute, adaptive, mismatch_a, seed = args

    a_hat = A_TRUE / mismatch  # r = a_true / a_hat parameterization

    rng = np.random.RandomState(seed)
    initial_state = np.array([rng.uniform(-0.5, 0.5)])

    agent, env = make_lqr_mpc(
        a=A_TRUE, b=B_TRUE, q=Q_COST, r=R_COST,
        a_hat=a_hat, b_hat=B_TRUE,
        horizon=HORIZON, recompute_interval=recompute,
        n_samples=N_SAMPLES, P=P_KNOTS, interp=INTERP,
        sigma=SIGMA, dt=DT_LQR,
        env_noise_std=ENV_NOISE, model_noise_std=MODEL_NOISE,
        initial_state=initial_state, seed=seed,
    )
    if adaptive:
        agent.adaptation = make_adapter(_build_adapt_args())

    # Run simulation
    _, _, history = run_simulation(agent, env, n_steps=N_STEPS, interval=None)

    # Extract data from history
    states, _, costs = history.get_state_action_cost()
    recompute_trace = history.get_item_history('recompute_interval')
    horizon_trace   = history.get_item_history('horizon')

    # Compute summary metrics
    duration_sec = N_STEPS * DT_LQR
    total_cost   = float(np.sum(costs))

    # Failure time: first step where |x| exceeds the divergence threshold.
    # Mirrors the cartpole convention with FAILURE_ANGLE.
    DIVERGENCE = 100.0
    failed = np.where(np.abs(states[:, 0]) > DIVERGENCE)[0]
    failure_sec = float(failed[0] * DT_LQR) if len(failed) > 0 else duration_sec

    # Replan boundaries: queue empty → new plan of length recompute_interval
    # is enqueued and a horizon-H rollout is computed. Σ ℓₖ over replan events
    # is the machine-independent compute proxy used in Fig 2.
    n_recomputations    = 0
    total_rollout_steps = 0
    queue_remaining     = 0
    for ri, h in zip(recompute_trace, horizon_trace):
        if queue_remaining == 0:
            n_recomputations    += 1
            total_rollout_steps += int(h)
            queue_remaining = int(ri)
        queue_remaining -= 1

    # Time-series traces only kept for the designated mismatch level
    rh_trace  = recompute_trace if mismatch == mismatch_a else None
    cum_trace = None
    if mismatch == mismatch_a:
        cum     = np.cumsum(costs[1:])
        elapsed = np.arange(1, len(cum) + 1) * DT_LQR
        cum_trace = cum / elapsed

    last_states = np.asarray(states[-20:])

    return (label, mismatch, total_cost, duration_sec, failure_sec,
            n_recomputations, rh_trace, cum_trace, last_states,
            total_rollout_steps)


def run_sweep(n_episodes=N_EPISODES, mismatches=None, mismatch_a=MISMATCH_A):
    """Run all conditions across mismatch levels; return sweep data dict."""
    if mismatches is None:
        mismatches = list(MISMATCHES)

    rng   = np.random.RandomState(SEED)
    seeds = rng.randint(0, 2**31, size=n_episodes)

    # One job per (condition, mismatch, episode)
    args_list = [
        (cond['label'], m, cond['recompute'], cond['adaptive'],
         mismatch_a, int(seeds[ep]))
        for cond in CONDITIONS
        for m in mismatches
        for ep in range(n_episodes)
    ]

    raw_results = run_pool(_worker, args_list)

    # Group results by condition and mismatch
    labels = [c['label'] for c in CONDITIONS]
    sweep_len           = {lab: {m: [] for m in mismatches} for lab in labels}
    sweep_cost          = {lab: {m: [] for m in mismatches} for lab in labels}
    sweep_failure       = {lab: {m: [] for m in mismatches} for lab in labels}
    sweep_recomp        = {lab: {m: [] for m in mismatches} for lab in labels}
    sweep_rollout_steps = {lab: {m: [] for m in mismatches} for lab in labels}
    last_states_dict    = {lab: {m: [] for m in mismatches} for lab in labels}
    sweep_rh_traces     = {lab: [] for lab in labels}
    sweep_cum_traces    = {lab: [] for lab in labels}

    for (label, m, total_cost, duration, failure,
         n_recomp, rh_trace, cum_trace, last_states, rollout_steps) in raw_results:
        sweep_len[label][m].append(duration)
        sweep_cost[label][m].append(total_cost)
        sweep_failure[label][m].append(failure)
        sweep_recomp[label][m].append(n_recomp)
        sweep_rollout_steps[label][m].append(rollout_steps)
        last_states_dict[label][m].append(last_states)

        if rh_trace is not None:
            sweep_rh_traces[label].append(rh_trace)
        if cum_trace is not None:
            sweep_cum_traces[label].append(cum_trace)

    return dict(
        mismatches=mismatches, mismatch_a=mismatch_a,
        sweep_len=sweep_len, sweep_cost=sweep_cost,
        sweep_failure=sweep_failure, sweep_recomp=sweep_recomp,
        sweep_rollout_steps=sweep_rollout_steps,
        last_states=last_states_dict,
        sweep_rh_traces=sweep_rh_traces, sweep_cum_traces=sweep_cum_traces,
        env='lqr_scalar',
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plot-only', action='store_true',
                        help='Skip sweep; load existing pkl.')
    args = parser.parse_args()

    path = os.path.join(RESULTS_DIR, PKL_NAME)
    if args.plot_only:
        with open(path, 'rb') as f:
            sweep = pickle.load(f)
        print(f'Loaded: {path}')
    else:
        sweep = run_sweep()
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(sweep, f)
        print(f'Saved: {path}')


if __name__ == '__main__':
    main()
