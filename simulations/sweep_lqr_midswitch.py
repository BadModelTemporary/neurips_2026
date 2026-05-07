"""Mid-episode mismatch sweep — scalar LQR column for Figure 2 row C.

Episode starts matched (a_env = a_hat = 1.5). At SWITCH_STEP = N_STEPS // 2
the environment's a multiplies by `post_factor` (the planning model is
never notified). Three conditions parallel the cartpole midswitch row:

    Fixed (R=1)            — performance ceiling
    Adaptive (R=2 init)    — TheoryStepAdaptation on (recompute, horizon)
    Fixed (R=5)            — slow-replan weak arm

Run from worktree root:

    python -m simulations.sweep_lqr_midswitch
    python -m simulations.sweep_lqr_midswitch --plot-only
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
from simulations.sweep_lqr_summary import (
    A_TRUE, B_TRUE, Q_COST, R_COST,
    ENV_NOISE, MODEL_NOISE, P_KNOTS, INTERP, SIGMA, N_SAMPLES,
    HORIZON, DT_LQR,
    _build_adapt_args,
)


# Episode setup (longer than summary so the post-switch dynamics get traced)
N_STEPS     = 200
SWITCH_STEP = N_STEPS // 2

# Single representative post-switch factor; figure 2 row C displays this one.
POST_FACTORS = [1.2]
N_EPISODES   = 20

# Recompute intervals match summary so the legend reads identically
_R_SHORT = 1
_R_LONG  = 5
_R_ADAPT = 2

CONDITIONS = [
    dict(recompute=_R_SHORT, adaptive=False, label='Fixed (R·dt=1.00s)'),
    dict(recompute=_R_ADAPT, adaptive=True,  label='Adaptive'),
    dict(recompute=_R_LONG,  adaptive=False, label='Fixed (R·dt=5.00s)'),
]

PKL_NAME = 'midswitch_lqr.pkl'

# Match cartpole / walker midswitch palette so the cross-env legend stays consistent
COND_COLORS = {
    'Fixed (R·dt=1.00s)': '#D64933',
    'Adaptive':           '#2E86AB',
    'Fixed (R·dt=5.00s)': '#E8A838',
}


def _midswitch_worker(args):
    """Run one mid-switch episode; return trace dict."""
    label, recompute, adaptive, post_factor, seed = args

    rng = np.random.RandomState(seed)
    initial_state = np.array([rng.uniform(-0.5, 0.5)])

    # Episode starts matched: a_hat = a_true = A_TRUE
    agent, env = make_lqr_mpc(
        a=A_TRUE, b=B_TRUE, q=Q_COST, r=R_COST,
        a_hat=A_TRUE, b_hat=B_TRUE,
        horizon=HORIZON, recompute_interval=recompute,
        n_samples=N_SAMPLES, P=P_KNOTS, interp=INTERP,
        sigma=SIGMA, dt=DT_LQR,
        env_noise_std=ENV_NOISE, model_noise_std=MODEL_NOISE,
        initial_state=initial_state, seed=seed,
    )

    # Fixed conditions get a monitor-only adapter so the snapshot schema
    # (error, running_error keys) is uniform across all three conditions.
    base = _build_adapt_args()
    if not adaptive:
        base = dict(base)
        base['adapt_params'] = ()
    agent.adaptation = make_adapter(base)

    switched = [False]

    def env_mismatch_fn(e, step_idx):
        # At the switch boundary, scale the env's a by post_factor; the
        # planning model is untouched so the agent now over- or
        # under-estimates the system gain depending on factor sign.
        if not switched[0] and step_idx >= SWITCH_STEP:
            e.A = e.A * post_factor
            switched[0] = True

    _, _, history = run_simulation(
        agent, env, n_steps=N_STEPS,
        env_mismatch_fn=env_mismatch_fn, interval=None,
    )

    states, _, costs = history.get_state_action_cost()
    tau = np.asarray(history.get_item_history('recompute_interval'), dtype=float)

    return dict(
        label=label, post_factor=post_factor,
        x=states[:, 0], cost=costs, tau=tau,
    )


def run_midswitch_sweep():
    """Run all conditions × post_factors × episodes; return sweep dict."""
    rng   = np.random.RandomState(SEED)
    seeds = rng.randint(0, 2**31, size=N_EPISODES)

    args_list = [
        (cond['label'], cond['recompute'], cond['adaptive'], pf, int(seeds[ep]))
        for cond in CONDITIONS
        for pf in POST_FACTORS
        for ep in range(N_EPISODES)
    ]

    raw = run_pool(_midswitch_worker, args_list)

    labels = [c['label'] for c in CONDITIONS]
    traces = {lab: {pf: [] for pf in POST_FACTORS} for lab in labels}
    for r in raw:
        traces[r['label']][r['post_factor']].append(r)

    out_traces = {}
    for lab in labels:
        out_traces[lab] = {}
        for pf in POST_FACTORS:
            eps = traces[lab][pf]
            stack = lambda key, eps=eps: np.stack([np.asarray(e[key]) for e in eps])
            out_traces[lab][pf] = dict(
                x=stack('x'),
                cost=stack('cost'),
                tau=stack('tau'),
            )

    return dict(
        labels=labels, post_factors=POST_FACTORS,
        switch_step=SWITCH_STEP, dt=DT_LQR, n_steps=N_STEPS,
        traces=out_traces,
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
        sweep = run_midswitch_sweep()
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(sweep, f)
        print(f'Saved: {path}')


if __name__ == '__main__':
    main()
