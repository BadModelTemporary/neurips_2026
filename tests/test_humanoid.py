"""Humanoid balance sanity tests: matched dynamics, sustained mismatch, mid-episode switch."""
import numpy as np

from agents.adaptation import (
    TheoryStepAdaptation, FTLEStepAdaptation, FTLEStochasticAdaptation,
)
from agents.mpc import make_mpc
from agents.mujoco_dynamics import HumanoidStandDynamics
from simulations.simulation import run_simulation
from tests.shared import (
    _assert_trajectory_stability, _log_fig1_metric, _save_test_artifacts,
)


_H = 40
_R = 1
_N = 30
_N_STEPS = 300


def _make_env(state_noise_std=0.0):
    env = HumanoidStandDynamics(stateless=False, mode='balance',
                                noise_std=state_noise_std)
    env.reset(env.get_default_initial_state())
    return env


def _run(H=_H, R=_R, N=_N, n_steps=_N_STEPS, mismatch_factor=1.0,
         adaptation=None, env_mismatch_fn=None, seed=42, state_noise_std=0.0):
    np.random.seed(seed)
    agent = make_mpc('humanoid_balance', H, R, N=N,
                     mismatch_factor=mismatch_factor)
    if adaptation is not None:
        agent.adaptation = adaptation
    env = _make_env(state_noise_std=state_noise_std)
    _, _, history = run_simulation(agent, env, n_steps=n_steps,
                                   env_mismatch_fn=env_mismatch_fn,
                                   interval=None)
    return history


def test_humanoid_basic():
    history = _run()
    _assert_trajectory_stability(history, 'humanoid_balance')
    _log_fig1_metric(history, 'humanoid_balance')
    _save_test_artifacts(history, 'humanoid_balance', 'test_humanoid_basic')


def test_humanoid_mismatch():
    history = _run(mismatch_factor=1.4)
    _assert_trajectory_stability(history, 'humanoid_balance')
    _log_fig1_metric(history, 'humanoid_balance')
    _save_test_artifacts(history, 'humanoid_balance', 'test_humanoid_mismatch')


def test_humanoid_midswitch():
    switch_step = _N_STEPS // 2
    post_factor = 1.2

    switched = [False]
    def env_mismatch_fn(e, step_idx):
        if not switched[0] and step_idx >= switch_step:
            e.apply_mismatch(post_factor, kind='gravity')
            switched[0] = True

    adapt = TheoryStepAdaptation(adapt=('recompute', 'horizon'),
                                 warmup_replans=5, noise_floor_window=10,
                                 max_recompute=3,
                                 min_horizon=30, max_horizon=50)
    history = _run(adaptation=adapt, env_mismatch_fn=env_mismatch_fn)
    _assert_trajectory_stability(history, 'humanoid_balance')
    _log_fig1_metric(history, 'humanoid_balance')
    _save_test_artifacts(history, 'humanoid_balance', 'test_humanoid_midswitch')


def test_humanoid_midswitch_pinned():
    """Pinned-bounds diagnostic: adaptation cannot move parameters away from
    the known-good fixed config (H=40, R=1). Lets us observe E_curr / eta /
    sigma in isolation from any closed-loop response.
    """
    switch_step = _N_STEPS // 2
    post_factor = 1.2

    switched = [False]
    def env_mismatch_fn(e, step_idx):
        if not switched[0] and step_idx >= switch_step:
            e.apply_mismatch(post_factor, kind='gravity')
            switched[0] = True

    adapt = TheoryStepAdaptation(adapt=('recompute', 'horizon'),
                                 warmup_replans=5, noise_floor_window=10,
                                 min_recompute=1, max_recompute=1,
                                 min_horizon=40, max_horizon=40)
    history = _run(adaptation=adapt, env_mismatch_fn=env_mismatch_fn)
    _assert_trajectory_stability(history, 'humanoid_balance')
    _log_fig1_metric(history, 'humanoid_balance')
    _save_test_artifacts(history, 'humanoid_balance',
                         'test_humanoid_midswitch_pinned')


def test_humanoid_matched_wide_bounds_long():
    """Algorithm-stability probe: wide-bounds adaptation, no env switch,
    600 steps. Tests whether AIMD relaxation in matched dynamics reaches a
    stabilizing fixed point or relaxes past the controller's stability margin.
    """
    adapt = TheoryStepAdaptation(adapt=('recompute', 'horizon'),
                                 warmup_replans=5, noise_floor_window=10,
                                 min_recompute=1, max_recompute=15,
                                 min_horizon=30, max_horizon=70)
    history = _run(adaptation=adapt, n_steps=600)
    _save_test_artifacts(history, 'humanoid_balance',
                         'test_humanoid_matched_wide_bounds_long')
    _log_fig1_metric(history, 'humanoid_balance')
    _assert_trajectory_stability(history, 'humanoid_balance')


def test_humanoid_matched_wide_bounds_long_noisy():
    """Process-noise hypothesis test: same as the matched_wide_bounds_long
    probe but with state noise injected on each env step. Tests whether
    adding noise gives the divergence-ratio estimator a working signal so
    AIMD finds an interior equilibrium rather than relaxing past stability.
    """
    adapt = TheoryStepAdaptation(adapt=('recompute', 'horizon'),
                                 warmup_replans=5, noise_floor_window=10,
                                 min_recompute=1, max_recompute=15,
                                 min_horizon=30, max_horizon=70)
    history = _run(adaptation=adapt, n_steps=600, state_noise_std=1e-4)
    _save_test_artifacts(history, 'humanoid_balance',
                         'test_humanoid_matched_wide_bounds_long_noisy')
    _log_fig1_metric(history, 'humanoid_balance')
    _assert_trajectory_stability(history, 'humanoid_balance')


def test_humanoid_matched_wide_bounds_long_noisy_smooth():
    """Phase-1 timescale probe: noisy matched dynamics with EWMA window
    increased 5x from default, per the timescale hierarchy. Tests whether
    smoother sigma reduces AIMD oscillation and produces an interior
    equilibrium rather than the tight-bound clamp seen at ewma_window=5.
    """
    adapt = TheoryStepAdaptation(adapt=('recompute', 'horizon'),
                                 warmup_replans=5, ewma_window=25,
                                 noise_floor_window=50,
                                 min_recompute=1, max_recompute=15,
                                 min_horizon=30, max_horizon=70)
    history = _run(adaptation=adapt, n_steps=600, state_noise_std=1e-4)
    _save_test_artifacts(history, 'humanoid_balance',
                         'test_humanoid_matched_wide_bounds_long_noisy_smooth')
    _log_fig1_metric(history, 'humanoid_balance')
    _assert_trajectory_stability(history, 'humanoid_balance')


def test_humanoid_midswitch_wide_bounds_noisy():
    """Original-failure probe with noise injected. Tests whether the
    no-signal pathology was the proximate cause of the wide-bounds-midswitch
    fall, by repeating the same scenario with a working sigma signal.
    """
    switch_step = _N_STEPS // 2
    post_factor = 1.2

    switched = [False]
    def env_mismatch_fn(e, step_idx):
        if not switched[0] and step_idx >= switch_step:
            e.apply_mismatch(post_factor, kind='gravity')
            switched[0] = True

    adapt = TheoryStepAdaptation(adapt=('recompute', 'horizon'),
                                 warmup_replans=5, noise_floor_window=10,
                                 min_recompute=1, max_recompute=15,
                                 min_horizon=30, max_horizon=70)
    history = _run(adaptation=adapt, env_mismatch_fn=env_mismatch_fn,
                   state_noise_std=1e-4)
    _save_test_artifacts(history, 'humanoid_balance',
                         'test_humanoid_midswitch_wide_bounds_noisy')
    _log_fig1_metric(history, 'humanoid_balance')
    _assert_trajectory_stability(history, 'humanoid_balance')


def test_humanoid_midswitch_wide_bounds_noisy_smooth():
    """Combined fix: noise plus increased EWMA window. Tests whether the
    timescale-corrected algorithm handles the original mid-switch failure
    case cleanly.
    """
    switch_step = _N_STEPS // 2
    post_factor = 1.2

    switched = [False]
    def env_mismatch_fn(e, step_idx):
        if not switched[0] and step_idx >= switch_step:
            e.apply_mismatch(post_factor, kind='gravity')
            switched[0] = True

    adapt = TheoryStepAdaptation(adapt=('recompute', 'horizon'),
                                 warmup_replans=5, ewma_window=25,
                                 noise_floor_window=50,
                                 min_recompute=1, max_recompute=15,
                                 min_horizon=30, max_horizon=70)
    history = _run(adaptation=adapt, env_mismatch_fn=env_mismatch_fn,
                   state_noise_std=1e-4)
    _save_test_artifacts(history, 'humanoid_balance',
                         'test_humanoid_midswitch_wide_bounds_noisy_smooth')
    _log_fig1_metric(history, 'humanoid_balance')
    _assert_trajectory_stability(history, 'humanoid_balance')


def test_humanoid_matched_wide_bounds_long_ftle():
    """FTLE-adapter probe: closed-loop divergence rate estimated from
    cumulative deviation against a noise-free nominal rollout. Tests
    whether the reformulated signal correctly identifies the controller's
    stability regime in matched dynamics with noise.
    """
    adapt = FTLEStepAdaptation(adapt=('recompute', 'horizon'),
                               epsilon=0.99,
                               warmup_replans=5,
                               renormalization_fraction=0.3,
                               closed_loop=False,
                               cost_fail_factor=10.0,
                               regression_window=50,
                               min_samples_for_fit=3,
                               min_recompute=1, max_recompute=3,
                               min_horizon=40, max_horizon=70)
    history = _run(adaptation=adapt, n_steps=600, state_noise_std=1e-4)
    _save_test_artifacts(history, 'humanoid_balance',
                         'test_humanoid_matched_wide_bounds_long_ftle')
    _log_fig1_metric(history, 'humanoid_balance')
    _assert_trajectory_stability(history, 'humanoid_balance')


def test_humanoid_matched_wide_bounds_long_ftle_stoch():
    """Stochastic 2D-search FTLE adapter probe: gradient-driven moves with
    persistent excitation, in place of AIMD's fixed-direction update.
    """
    adapt = FTLEStochasticAdaptation(adapt=('recompute', 'horizon'),
                                     epsilon=0.99,
                                     warmup_replans=5,
                                     renormalization_fraction=0.3,
                                     closed_loop=False,
                                     cost_fail_factor=5.0,
                                     perturbation_std=0.5,
                                     regression_window=50,
                                     min_samples_for_fit=3,
                                     min_recompute=1, max_recompute=2,
                                     min_horizon=40, max_horizon=70)
    history = _run(adaptation=adapt, n_steps=600, state_noise_std=1e-4)
    _save_test_artifacts(history, 'humanoid_balance',
                         'test_humanoid_matched_wide_bounds_long_ftle_stoch')
    _log_fig1_metric(history, 'humanoid_balance')
    _assert_trajectory_stability(history, 'humanoid_balance')


def test_humanoid_mismatch_wide_bounds_long_ftle():
    """FTLE-adapter probe under sustained model mismatch (gravity factor 1.4).
    Algorithm should detect mismatch-driven divergence and stay tighter.
    """
    adapt = FTLEStepAdaptation(adapt=('recompute', 'horizon'),
                               epsilon=0.99,
                               warmup_replans=5,
                               renormalization_fraction=0.3,
                               closed_loop=False,
                               cost_fail_factor=10.0,
                               regression_window=50,
                               min_samples_for_fit=3,
                               min_recompute=1, max_recompute=3,
                               min_horizon=40, max_horizon=70)
    history = _run(adaptation=adapt, n_steps=600, state_noise_std=1e-4,
                   mismatch_factor=1.4)
    _save_test_artifacts(history, 'humanoid_balance',
                         'test_humanoid_mismatch_wide_bounds_long_ftle')
    _log_fig1_metric(history, 'humanoid_balance')
    _assert_trajectory_stability(history, 'humanoid_balance')


def test_humanoid_mismatch_wide_bounds_long_ftle_stoch():
    """Stochastic FTLE-adapter probe under sustained mismatch."""
    adapt = FTLEStochasticAdaptation(adapt=('recompute', 'horizon'),
                                     epsilon=0.99,
                                     warmup_replans=5,
                                     renormalization_fraction=0.3,
                                     closed_loop=False,
                                     cost_fail_factor=10.0,
                                     regression_window=50,
                                     min_samples_for_fit=3,
                                     min_recompute=1, max_recompute=15,
                                     min_horizon=30, max_horizon=70)
    history = _run(adaptation=adapt, n_steps=600, state_noise_std=1e-4,
                   mismatch_factor=1.4)
    _save_test_artifacts(history, 'humanoid_balance',
                         'test_humanoid_mismatch_wide_bounds_long_ftle_stoch')
    _log_fig1_metric(history, 'humanoid_balance')
    _assert_trajectory_stability(history, 'humanoid_balance')


def test_humanoid_midswitch_pinned_noisy():
    """Clean sigma observation with noise: pinned bounds prevent AIMD
    actuation, so we observe the noise-driven sigma trace without any
    closed-loop response. Reference for what sigma looks like when it is
    actually meaningful and the controller is held at a known-good config.
    """
    switch_step = _N_STEPS // 2
    post_factor = 1.2

    switched = [False]
    def env_mismatch_fn(e, step_idx):
        if not switched[0] and step_idx >= switch_step:
            e.apply_mismatch(post_factor, kind='gravity')
            switched[0] = True

    adapt = TheoryStepAdaptation(adapt=('recompute', 'horizon'),
                                 warmup_replans=5, ewma_window=25,
                                 noise_floor_window=50,
                                 min_recompute=1, max_recompute=1,
                                 min_horizon=40, max_horizon=40)
    history = _run(adaptation=adapt, env_mismatch_fn=env_mismatch_fn,
                   state_noise_std=1e-4)
    _save_test_artifacts(history, 'humanoid_balance',
                         'test_humanoid_midswitch_pinned_noisy')
    _log_fig1_metric(history, 'humanoid_balance')
    _assert_trajectory_stability(history, 'humanoid_balance')


def test_humanoid_matched_fixed_sparse_long():
    """Saturation-bandwidth probe: non-adaptive R=15, H=30, matched
    dynamics, 600 steps. Tests whether the AIMD saturation point is itself
    viable for humanoid balance, independent of any algorithm dynamics.
    """
    history = _run(H=30, R=15, n_steps=600)
    _save_test_artifacts(history, 'humanoid_balance',
                         'test_humanoid_matched_fixed_sparse_long')
    _log_fig1_metric(history, 'humanoid_balance')
    _assert_trajectory_stability(history, 'humanoid_balance')


def test_humanoid_midswitch_wide_bounds():
    """Failure-mode probe: same gravity switch as test_humanoid_midswitch,
    but with the default-registry AIMD bounds so the see-sawing has more
    room to amplify. Saves the diagnostic plot before asserting safety so
    the artifact exists whether the controller falls or not.
    """
    switch_step = _N_STEPS // 2
    post_factor = 1.2

    switched = [False]
    def env_mismatch_fn(e, step_idx):
        if not switched[0] and step_idx >= switch_step:
            e.apply_mismatch(post_factor, kind='gravity')
            switched[0] = True

    adapt = TheoryStepAdaptation(adapt=('recompute', 'horizon'),
                                 warmup_replans=5, noise_floor_window=10,
                                 min_recompute=1, max_recompute=15,
                                 min_horizon=30, max_horizon=70)
    history = _run(adaptation=adapt, env_mismatch_fn=env_mismatch_fn)
    _save_test_artifacts(history, 'humanoid_balance',
                         'test_humanoid_midswitch_wide_bounds')
    _log_fig1_metric(history, 'humanoid_balance')
    _assert_trajectory_stability(history, 'humanoid_balance')
