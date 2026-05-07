"""Manuscript figure generation. One function per figure, one SVG per panel."""

import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from configs import *
from simulations import sweep_cartpole_summary as scs
from simulations import sweep_walker_summary as sws
from simulations import sweep_humanoid_balance_summary as shbs
from simulations import sweep_lqr_summary as sls
from visualization.plots_cartpole import plot_cost_and_duration_vs_mismatch
from visualization import heatmaps


# Keyed by env so the schedule + success-rate panels can be reused across
# cartpole / walker / humanoid / lqr columns without branching internally.
_FIG2_ENV_STYLES = {
    'cartpole': dict(palette=scs.COND_COLORS,
                     xlabel=r'Mismatch ratio $r$ (pole length)'),
    'walker':   dict(palette=sws.COND_COLORS,
                     xlabel=r'Mismatch ratio $r$ (torso mass)'),
    'humanoid': dict(palette=shbs.COND_COLORS,
                     xlabel=r'Mismatch ratio $r$ (gravity)'),
    'lqr':      dict(palette=sls.COND_COLORS,
                     xlabel=r'Mismatch ratio $r$ ($a/\hat{a}$)'),
}

# Operating points for per-replan compute time: t_ms = alpha * N * H + intercept,
# fit by simulations.diagnostics.run_timing_model_probe and stored in
# data/results/timing_models.pkl. (N, H) here matches PROPOSAL_CONFIGS['<env>']['N']
# and the H_<env> constants in simulations/sweep_<env>_adaptive.py.
_OPERATING_NH = {
    'cartpole': (30, 44),
    'walker':   (30, 67),
    'humanoid': (30, 85),  # 'humanoid' style key, env name 'humanoid_balance'
    'lqr':      (30, 10),  # LQR uses N=30 samples, HORIZON=10 from sweep_lqr_summary
}

# Fictional per-replan time for the scalar LQR column. The MuJoCo timing-model
# pickle does not have an LQR row; the scalar planner runs in microseconds, so
# this is a placeholder that keeps the y-axis scale comparable across columns
# rather than a measured fit.
_LQR_T_MS_PER_REPLAN = 0.05

_TIMING_MODEL_PATH = os.path.join(RESULTS_DIR, 'timing_models.pkl')


def _t_ms_per_replan(env_style_key):
    """Return single-thread MuJoCo replan time (ms) for the env's operating (N, H).

    env_style_key is the key used by _FIG2_ENV_STYLES ('cartpole'/'walker'/'humanoid'/'lqr');
    the on-disk timing pickle is keyed by env_name ('humanoid_balance' for humanoid).
    The LQR column has no measured timing model and uses a fixed placeholder.
    """
    if env_style_key == 'lqr':
        return _LQR_T_MS_PER_REPLAN
    import pickle
    pkl_key = 'humanoid_balance' if env_style_key == 'humanoid' else env_style_key
    with open(_TIMING_MODEL_PATH, 'rb') as f:
        models = pickle.load(f)
    N, H = _OPERATING_NH[env_style_key]
    p = models[pkl_key]
    return float(p['alpha'] * N * H + p['intercept'])


_PARETO_MARKERS = ('o', 's', '^')  # matched-fast, slow, adaptive (palette order)

# Reader-facing condition labels by palette index. Keep the underlying
# COND_COLORS keys untouched (they index pickle dicts) — only the legend text
# changes.
_FIG2_DISPLAY_LABELS = (
    'Fixed frequent recompute',    # palette[0] — matched-fast Fixed
    'Fixed infrequent recompute',  # palette[1] — slow Fixed
    'Adaptive',                    # palette[2] — paper method
)

# Main-figure (3-condition) view: Fixed-frequent (ceiling) + Fixed-matched-best
# (no-adapt counterfactual) + Adaptive. Indexes into palette = COND_COLORS
# values in their dict-insertion order across all four env summary modules.
_FIG2_MAIN_PALETTE_INDICES = (0, 1, 2)
_FIG2_MAIN_DISPLAY_LABELS = (
    'Fixed (frequent)',
    'Fixed (matched-best)',
    'Adaptive',
)


def _physical_success_from_last_states(episodes, specs):
    """Per-episode physical success from last-states window.

    episodes: list of (n_terminal, state_dim) arrays (one per seed).
    specs: list of clause dicts from heatmaps.PHYSICAL_SUCCESS.
    Returns float array of shape (n_episodes,).
    """
    stacked = np.stack(episodes, axis=0)   # (n_ep, n_window, state_dim)
    masks = [heatmaps._eval_clause(stacked, s) for s in specs]
    return np.logical_and.reduce(masks).astype(float)


def _draw_success_rate_panel(ax, sweep, letter, env='cartpole',
                             show_legend=True, show_xlabel=True,
                             show_ylabel=True):
    """Per-seed physical success rate vs r, K-free.

    Uses sweep_last_states + PHYSICAL_SUCCESS criteria (Fig 1 convention).
    Plots only the main-figure (2-condition) view: Fixed (matched-best) + Adaptive.
    """
    palette = _FIG2_ENV_STYLES[env]['palette']
    all_labels = list(palette.keys())
    labels = [all_labels[i] for i in _FIG2_MAIN_PALETTE_INDICES]
    mism    = list(sweep['mismatches'])

    sweep_env = sweep['env']
    sweep_ls = sweep.get('last_states') or sweep['sweep_last_states']
    phys_specs = heatmaps.PHYSICAL_SUCCESS[sweep_env]

    for li, lab in enumerate(labels):
        rates, ses = [], []
        for r in mism:
            success = _physical_success_from_last_states(
                sweep_ls[lab][r], phys_specs)
            n = len(success)
            p = float(success.mean())
            rates.append(p)
            # Binomial SE for a Bernoulli proportion
            ses.append(float(np.sqrt(p * (1.0 - p) / n)) if n > 0 else 0.0)
        rates = np.asarray(rates); ses = np.asarray(ses)
        color = palette[lab]
        marker = _PARETO_MARKERS[(_FIG2_MAIN_PALETTE_INDICES[li]) % len(_PARETO_MARKERS)]
        display = _FIG2_MAIN_DISPLAY_LABELS[li]
        ax.fill_between(mism, np.clip(rates - ses, 0.0, 1.0),
                        np.clip(rates + ses, 0.0, 1.0),
                        color=color, alpha=0.2, linewidth=0)
        ax.plot(mism, rates, '-', marker=marker, ms=4.5, lw=1.3,
                color=color, label=display)

    if show_xlabel:
        ax.set_xlabel('Model mismatch')
    if show_ylabel:
        ax.set_ylabel('Success rate')
    ax.set_ylim(-0.02, 1.05)
    ax.axhline(0.9, color='0.6', ls=':', lw=0.7, zorder=0)
    if show_legend:
        # lower-left lands in the empty region below the success-rate plateau
        # for cartpole r<=1.6; small font + framealpha avoids overlap with the
        # cliff at r>=1.7.
        ax.legend(loc='lower left', fontsize=7, frameon=True,
                  framealpha=0.9, borderpad=0.4, handletextpad=0.5,
                  borderaxespad=0.4)
    ax.grid(True, alpha=0.2)
    if letter is not None:
        _panel_letter(ax, letter)


_ENV_TITLES = {
    'lqr':      'Scalar LQR (gain $a$)',
    'cartpole': 'Cartpole (pole length)',
    'walker':   'Walker (torso mass)',
    'humanoid': 'Humanoid balance (gravity)',
}


def _draw_midswitch_cost_panel(ax, sweep, env, show_ylabel=True):
    """1-second rolling cost rate per condition during a mid-switch.

    Mirrors the cost-trace logic in supplement.figure_supp_midswitch_cost_traces
    so figure 2 row C and the supplement stay aligned.
    """
    palette = _FIG2_ENV_STYLES[env]['palette']
    labels = list(palette.keys())
    dt = float(sweep['dt'])
    n_steps = int(sweep['n_steps'])
    switch_t = float(sweep['switch_step']) * dt
    t = np.arange(n_steps) * dt
    post_factor = sweep['post_factors'][0]
    window = max(1, round(1.0 / dt))

    ax.axvspan(0, switch_t, color='0.93', zorder=0)
    ax.axvline(switch_t, color='0.4', ls=':', lw=0.8)

    for lab in labels:
        if lab not in sweep['traces']:
            continue
        cost = np.asarray(sweep['traces'][lab][post_factor]['cost'], dtype=float)
        cs = np.nancumsum(cost, axis=1)
        rate = np.empty_like(cost)
        rate[:, :window] = cs[:, :window] / np.arange(1, window + 1)
        rate[:, window:] = (cs[:, window:] - cs[:, :-window]) / window
        rate /= dt
        mean = np.nanmean(rate, axis=0)
        sem = np.nanstd(rate, axis=0, ddof=1) / np.sqrt(rate.shape[0])
        color = palette[lab]
        ax.plot(t, mean, color=color, lw=1.3)
        ax.fill_between(t, np.maximum(mean - sem, 0), mean + sem,
                        color=color, alpha=0.2, linewidth=0)

    ax.set_xlabel('Time (s)')
    if show_ylabel:
        ax.set_ylabel('Cost / s')
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.2)


def _compose_figure_2_panels(lqr_summary, cartpole_summary, walker_summary,
                             humanoid_summary,
                             lqr_midswitch, cartpole_midswitch, walker_midswitch,
                             humanoid_midswitch, output_path):
    """3×4 stack: rows = (success rate, compute schedule, mid-switch cost rate);
    cols = LQR theoretical column followed by cartpole, walker, humanoid balance.

    Rows A and B share x per column (mismatch ratio r); row C uses time and
    stays independent. Row A shares y across columns ([0, 1]); rows B and C
    keep per-env scales because compute budgets and cost units differ.
    A single legend in the LQR success-rate panel covers all three rows
    because they share the Fixed-frequent / Fixed-matched-best / Adaptive
    condition palette.
    """
    panel_w, panel_h = 2.4, 1.95
    n_cols = 4
    fig, axes = plt.subplots(
        3, n_cols,
        figsize=(panel_w * n_cols + 0.3, panel_h * 3),
        layout='constrained',
    )
    # Share x between the success and schedule rows (mismatch ratio).
    for c in range(n_cols):
        axes[1, c].sharex(axes[0, c])
    # Share y across the success row (all in [0, 1]).
    for c in range(1, n_cols):
        axes[0, c].sharey(axes[0, 0])

    summary_pairs = [
        (lqr_summary,      'lqr'),
        (cartpole_summary, 'cartpole'),
        (walker_summary,   'walker'),
        (humanoid_summary, 'humanoid'),
    ]
    midswitch_pairs = [
        (lqr_midswitch,      'lqr'),
        (cartpole_midswitch, 'cartpole'),
        (walker_midswitch,   'walker'),
        (humanoid_midswitch, 'humanoid'),
    ]

    for col, (sweep, env) in enumerate(summary_pairs):
        axes[0, col].set_title(_ENV_TITLES[env])
        if sweep is None:
            _draw_stub(axes[0, col], 'success',  None)
            _draw_stub(axes[1, col], 'schedule', None)
            continue
        # Single shared legend lives in the LQR success-rate panel where
        # lines plateau near 1.0 and the lower-left is empty until the
        # failure cliff — the only consistently free region across panels.
        _draw_success_rate_panel(
            axes[0, col], sweep, letter=None, env=env,
            show_legend=(col == 0 and env == 'lqr'),
            show_xlabel=False,
            show_ylabel=(col == 0),
        )
        _draw_compute_schedule_panel(
            axes[1, col], sweep, letter=None, env=env,
            show_legend=False, show_xlabel=True, show_title=False,
            show_ylabel=(col == 0),
        )
        # Success row shares y across columns; the schedule row keeps its
        # own y scale per column because compute budgets differ across envs.
        if col != 0:
            axes[0, col].tick_params(axis='y', labelleft=False)
        plt.setp(axes[0, col].get_xticklabels(), visible=False)

    for col, (sweep, env) in enumerate(midswitch_pairs):
        if sweep is None:
            _draw_stub(axes[2, col], 'mid-switch', None)
            continue
        _draw_midswitch_cost_panel(axes[2, col], sweep, env=env,
                                   show_ylabel=(col == 0))

    # Row letters at the upper-left of column-0 panels — Fig 1 convention.
    letter_fs = matplotlib.rcParams['axes.titlesize'] * 1.2
    for row, lab in [(0, 'A'), (1, 'B'), (2, 'C')]:
        axes[row, 0].text(
            -0.28, 1.04, lab, transform=axes[row, 0].transAxes,
            fontweight='bold', va='bottom', ha='right', fontsize=letter_fs,
        )

    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def _draw_compute_schedule_panel(ax, sweep, letter, env='cartpole',
                                 show_legend=True, show_xlabel=True,
                                 show_ylabel=True, show_title=True):
    """Lookahead-steps schedule per condition vs mismatch r.

    x = mismatch r (matches Fig 1's "what the world does" axis).
    y = total planner lookahead steps per episode (Σ_k ℓ_k, ×10³).
        Machine-independent compute proxy that responds to BOTH knobs the
        joint adapter moves (R reduces n_replans; H reduces per-replan
        rollout length). Older wall-clock metric used a fixed t_replan
        computed at H_init and silently hid theory's H knob.
    """
    palette = _FIG2_ENV_STYLES[env]['palette']
    all_labels = list(palette.keys())
    labels = [all_labels[i] for i in _FIG2_MAIN_PALETTE_INDICES]
    mism    = list(sweep['mismatches'])
    h_init = _OPERATING_NH[env][1]
    has_rollout_field = 'sweep_rollout_steps' in sweep

    for li, lab in enumerate(labels):
        means, ses = [], []
        for r in mism:
            if has_rollout_field and sweep['sweep_rollout_steps'][lab][r]:
                per_seed = np.asarray(sweep['sweep_rollout_steps'][lab][r]) / 1000.0
            else:
                per_seed = np.asarray(sweep['sweep_recomp'][lab][r]) * float(h_init) / 1000.0
            n = len(per_seed)
            means.append(float(per_seed.mean()))
            ses.append(float(per_seed.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0)
        means = np.asarray(means); ses = np.asarray(ses)
        color = palette[lab]
        marker = _PARETO_MARKERS[(_FIG2_MAIN_PALETTE_INDICES[li]) % len(_PARETO_MARKERS)]
        display = _FIG2_MAIN_DISPLAY_LABELS[li]
        ax.fill_between(mism, np.maximum(means - ses, 0.0), means + ses,
                        color=color, alpha=0.2, linewidth=0)
        ax.plot(mism, means, '-', marker=marker, ms=4.5, lw=1.3,
                color=color, label=display)

    if show_xlabel:
        ax.set_xlabel('Model mismatch')
    if show_ylabel:
        ax.set_ylabel(r'Total planning cost ($\times 10^3$)', fontsize=8)
    ax.set_ylim(bottom=0)
    if show_legend:
        ax.legend(loc='best', fontsize=7)
    ax.grid(True, alpha=0.2)
    # show_title kept for backward compat; t_replan no longer meaningful
    # under the lookahead-steps axis, so it's a no-op now.
    del show_title
    if letter is not None:
        _panel_letter(ax, letter)


# Shared by populated and stub panels so they line up after savefig(bbox='tight').
_FIG2_PANEL_SIZE = (5.0, 2.7)
_FIG2_LETTER_XY = (-0.18, 1.02)


def _panel_letter(ax, letter):
    """Place a bold panel letter outside the upper-left of `ax`.

    Uses axes coordinates so the letter sits at a consistent position
    across panels regardless of y-label width. Savefig with tight bbox
    preserves the letter because it is part of the figure.
    """
    x, y = _FIG2_LETTER_XY
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=12 * SCALE_TEXT, fontweight='bold', va='top', ha='right',
    )


def _stub_panel(path, label='Placeholder', letter=None,
                figsize=_FIG2_PANEL_SIZE):
    """Save a minimal placeholder panel.

    Italic grey label centered on a blank axis-less canvas. Matches the
    visual weight of the data panels without advertising missing data.
    """
    fig, ax = plt.subplots(figsize=figsize, layout='constrained')
    ax.text(
        0.5, 0.5, label,
        ha='center', va='center', transform=ax.transAxes,
        style='italic', color='#777777',
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if letter is not None:
        _panel_letter(ax, letter)
    fig.savefig(path, dpi=300, bbox_inches=None)
    plt.close(fig)


def _plot_single_heatmap(ax, data, horizons_sec, recomputes_sec, title, norm, cmap='viridis'):
    """Plot a single cost rate heatmap on the given axis."""
    im = ax.imshow(data, aspect='auto', cmap=cmap, norm=norm, origin='lower')

    x_ticks = range(0, len(horizons_sec), max(1, len(horizons_sec) // 6))
    ax.set_xticks(list(x_ticks))
    ax.set_xticklabels([f'{horizons_sec[i]:.1f}' for i in x_ticks])

    y_ticks = range(0, len(recomputes_sec), max(1, len(recomputes_sec) // 5))
    ax.set_yticks(list(y_ticks))
    ax.set_yticklabels([f'{recomputes_sec[i]:.2f}' for i in y_ticks])

    ax.set_xlabel('Horizon (s)')
    ax.set_ylabel('Recompute Interval (s)')
    ax.set_title(title)
    return im


def _plot_discrimination(ax, landscapes, factor_key, xlabel):
    """Plot cost discrimination ratio vs mismatch factor."""
    factors = [d[factor_key] for d in landscapes]
    discs = [d['discrimination'] for d in landscapes]
    sems = [d['discrimination_sem'] for d in landscapes]

    ax.errorbar(factors, discs, yerr=sems, fmt='o-', markersize=4, capsize=3, lw=1.2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Best / Median Cost')
    ax.set_title('Cost Discrimination')
    ax.axhline(1.0, ls=':', color='gray', alpha=0.5)
    ax.grid(alpha=0.3)


def _plot_action_cost(ax, landscapes, highlight_factors, factor_key, action_key, xlabel):
    """Plot first action vs evaluated cost for selected mismatch levels."""
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(highlight_factors)))

    for factor, color in zip(highlight_factors, colors):
        entry = min(landscapes, key=lambda d: abs(d[factor_key] - factor))
        actions = entry[action_key]
        evals = entry['evaluations']

        n_bins = 30
        bin_edges = np.linspace(np.percentile(actions, 2), np.percentile(actions, 98), n_bins + 1)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        bin_idx = np.digitize(actions, bin_edges) - 1
        bin_idx = np.clip(bin_idx, 0, n_bins - 1)

        bin_medians = np.array([
            np.median(evals[bin_idx == b]) if np.any(bin_idx == b) else np.nan
            for b in range(n_bins)
        ])
        valid = ~np.isnan(bin_medians)

        label_val = f'{factor:.1f}' if factor != int(factor) else f'{int(factor)}'
        ax.plot(
            bin_centers[valid], bin_medians[valid],
            '-', color=color, lw=1.5, label=f'{label_val}',
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel('Evaluated Cost')
    ax.set_title('Action-Cost Landscape')
    ax.legend(title='Model/Env', loc='best')
    ax.grid(alpha=0.3)


def figure_diagnostics(mismatch_sweep=None,
                       cartpole_landscapes=None,
                       output_dir=FIGURES_DIR, savefig=True):
    """Diagnostic panels (not in current manuscript).

    Cost-vs-mismatch, cost discrimination, and action-cost landscape
    breakdowns. Kept runnable for sanity checks.

    mismatch_sweep: list of dicts from run_mismatch_sweep (cartpole)
    cartpole_landscapes: list of dicts with keys length_factor, first_actions, evaluations, discrimination
    """
    if not savefig:
        return
    os.makedirs(output_dir, exist_ok=True)

    if mismatch_sweep is not None:
        length_factors = [d['length_factor'] for d in mismatch_sweep]
        mean_cost_rates = [d['mean_cost_rate'] for d in mismatch_sweep]
        sem_cost_rates = [d['sem_cost_rate'] for d in mismatch_sweep]
        mean_durations = [d['mean_duration_sec'] for d in mismatch_sweep]
        sem_durations = [d['sem_duration_sec'] for d in mismatch_sweep]

        fig, ax1 = plt.subplots()
        ax2 = ax1.twinx()
        plot_cost_and_duration_vs_mismatch(
            ax1, ax2, length_factors, mean_cost_rates, sem_cost_rates,
            mean_durations, sem_durations, label='MPC (H=1.0s; R=0.02s)',
            cost_label='Cost Rate (cost/s)',
        )

        ax1.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir + 'figdiag_A' + FIG_FMT, dpi=300)
        plt.close(fig)
    else:
        _stub_panel(output_dir + 'figdiag_A' + FIG_FMT, 'Cartpole: cost rate vs mismatch')

    if cartpole_landscapes is not None:
        fig, ax = plt.subplots()
        _plot_discrimination(ax, cartpole_landscapes, 'length_factor',
                             'Pole Length: Model / Env')
        fig.tight_layout()
        fig.savefig(output_dir + 'figdiag_B' + FIG_FMT, dpi=300)
        plt.close(fig)
    else:
        _stub_panel(output_dir + 'figdiag_B' + FIG_FMT, 'Cartpole: cost discrimination')

    if cartpole_landscapes is not None:
        fig, ax = plt.subplots()
        _plot_action_cost(
            ax, cartpole_landscapes,
            highlight_factors=[0.5, 1.0, 2.0],
            factor_key='length_factor',
            action_key='first_actions',
            xlabel='First Action (force, N)',
        )
        fig.tight_layout()
        fig.savefig(output_dir + 'figdiag_C' + FIG_FMT, dpi=300)
        plt.close(fig)
    else:
        _stub_panel(output_dir + 'figdiag_C' + FIG_FMT, 'Cartpole: action-cost landscape')

_FIG1_ROW_LABELS = [
    ('cartpole',         'CartPole',         'A'),
    ('walker',           'Walker',           'B'),
    ('humanoid_balance', 'Humanoid Balance', 'C'),
]


def _draw_fig1_stub_row(ax_row, env_label, letter):
    """Fill a row of 4 axes with a single italic grey placeholder.

    Keeps the composed figure valid when a grid pickle is missing.
    """
    for i, ax in enumerate(ax_row):
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    ax_row[0].text(
        2.0, 0.5, f'{env_label} — grid_{env_label.lower().replace(" ", "_")}.pkl not found',
        ha='center', va='center', transform=ax_row[0].transAxes,
        style='italic', color='#777777',
    )
    ax_row[0].text(
        -0.28, 1.04, letter,
        transform=ax_row[0].transAxes,
        fontweight='bold', va='bottom', ha='right',
        fontsize=plt.rcParams['axes.titlesize'] * 1.2,
    )


def _set_lqr_col_titles(ax_row, eigen_cases, a_true, b_true):
    """Set (a_hat, b_hat) column titles on the LQR row.

    Replaces the 'Mismatch ratio = X' title that plot_heatmap_row sets
    for MuJoCo rows; the LQR parameterization uses a separate notation.
    """
    for ax, (a_hat, b_hat) in zip(ax_row, eigen_cases):
        if abs(a_hat - a_true) < 1e-12 and abs(b_hat - b_true) < 1e-12:
            ax.set_title('No mismatch')
        else:
            ax.set_title(rf'$\hat{{a}}={a_hat},\ \hat{{b}}={b_hat}$')


def _compose_figure_1(results_by_env, dt, output_path, lqr_grid=None,
                      stability_K=4.0, criterion='physical',
                      success_threshold=0.9):
    """Single-figure composition of the Figure 1 heatmap grid.

    3×4 (CartPole / Walker / Humanoid Balance) when `lqr_grid is None`;
    4×4 with a Scalar LQR-MPC top row when `lqr_grid` is provided. Uses
    one `plt.subplots(nrows, 4)` call so panel dimensions stay uniform
    across rows. Each row gets its own LogNorm colorbar on the right.
    Panel letters are drawn via axes-coords bold text (fig3 convention).
    """
    has_lqr = lqr_grid is not None
    ncols = 4
    nrows = 4 if has_lqr else 3
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(1.9 * ncols + 1.2, 1.6 * nrows + 0.4),
        constrained_layout=True,
    )
    # Tighten layout padding now that imshow uses aspect='auto'
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02,
                                wspace=0.04, hspace=0.04)

    # Optional LQR row uses cell_mean criterion and step-based axis units
    if has_lqr:
        lqr_dt = float(lqr_grid.get('dt', 1.0))
        heatmaps.plot_heatmap_row(
            axes[0], lqr_grid, 'Scalar LQR-MPC', lqr_dt,
            cbar_label='Cost per step',
            stability_K=stability_K,
            letter=None,
            show_col_titles=False,
            show_xlabel=True,
            show_row_label=True,
            ylabel_text='Replan interval (steps)',
            colorbar=True,
            cbar_stability_suffix=False,
            criterion='cell_mean',
            success_threshold=success_threshold,
            xlabel_text='Horizon (steps)',
        )
        eigen_cases = lqr_grid.get(
            'eigen_cases',
            [(a, 1.0) for a in lqr_grid['mismatch_factors']],
        )
        a_true = lqr_grid['params']['a_true']
        b_true = lqr_grid['params']['b_true']
        _set_lqr_col_titles(axes[0], eigen_cases, a_true, b_true)

    # MuJoCo rows; offset by 1 when the LQR row occupies row 0.
    mujoco_offset = 1 if has_lqr else 0
    n_mujoco = len(_FIG1_ROW_LABELS)
    for i, (env_key, env_label, letter) in enumerate(_FIG1_ROW_LABELS):
        row_idx = i + mujoco_offset
        ax_row = axes[row_idx]
        result = results_by_env.get(env_key)
        if result is None:
            _draw_fig1_stub_row(ax_row, env_label, letter)
            continue
        env_dt = result.get('dt', dt)
        is_bottom = i == n_mujoco - 1
        heatmaps.plot_heatmap_row(
            ax_row, result, env_label, env_dt,
            cbar_label=heatmaps.CBAR_LABELS_SHORT.get(env_key),
            stability_K=stability_K,
            letter=None,                 # drawn below in fig coords
            show_col_titles=True,
            show_xlabel=is_bottom if has_lqr else False,
            show_row_label=True,         # env name on leftmost ylabel
            ylabel_text='Replan interval (s)' if has_lqr else None,
            colorbar=True,
            cbar_stability_suffix=False,
            criterion=criterion,
            success_threshold=success_threshold,
        )

    if not has_lqr:
        fig.supxlabel('Planning horizon (s)')
        fig.supylabel('Replan interval (s)')

    # Panel letters in axes-relative coords so constrained_layout reserves
    # the space and they always sit clearly above the column title row.
    letters = ['A', 'B', 'C', 'D'][:nrows]
    for row_idx, letter in enumerate(letters):
        if not has_lqr:
            env_key = _FIG1_ROW_LABELS[row_idx][0]
            if results_by_env.get(env_key) is None:
                continue
        axes[row_idx, 0].text(
            -0.12, 1.06, letter,
            transform=axes[row_idx, 0].transAxes,
            fontweight='bold', va='bottom', ha='right',
            fontsize=matplotlib.rcParams['axes.titlesize'] * 1.2,
        )

    fig.savefig(output_path, dpi=300, bbox_inches=None)
    plt.close(fig)


def figure_1(cartpole_grid=None, walker_grid=None, humanoid_balance_grid=None,
             lqr_grid=None, output_dir=FIGURES_DIR, savefig=True,
             stability_K=4.0, criterion='physical', success_threshold=0.9):
    """Manuscript Figure 1 — heatmap grid.

    Rows: A = CartPole, B = Walker, C = Humanoid Balance (default 3×4).
    With `lqr_grid` provided, prepends a Scalar LQR-MPC row so the layout
    becomes 4×4 with rows A = LQR, B = CartPole, C = Walker, D = Humanoid
    Balance. Columns: four mismatch levels (col 0 matched, cols 1–3
    increasing). White `///` hatches mark cells where the per-seed
    success rate is at least `success_threshold`. With
    `criterion='physical'` (default) success is a K-free physical
    end-state criterion (issue #181); with `criterion='k_cost'` it is
    per-seed cost ≤ `stability_K × matched_best`. The LQR row uses
    `cell_mean` regardless.
    """
    if not savefig:
        return
    os.makedirs(output_dir, exist_ok=True)

    results_by_env = {
        'cartpole':         cartpole_grid,
        'walker':           walker_grid,
        'humanoid_balance': humanoid_balance_grid,
    }
    heatmaps.build_figure_1(results_by_env, DT, output_dir,
                            fig_fmt=FIG_FMT, stability_K=stability_K,
                            criterion=criterion,
                            success_threshold=success_threshold)
    _compose_figure_1(results_by_env, DT,
                      output_dir + 'fig1_final' + FIG_FMT,
                      lqr_grid=lqr_grid,
                      stability_K=stability_K,
                      criterion=criterion,
                      success_threshold=success_threshold)


def _draw_stub(ax, label, letter):
    """Draw a minimal placeholder onto a pre-existing axis."""
    ax.text(
        0.5, 0.5, label,
        ha='center', va='center', transform=ax.transAxes,
        style='italic', color='#777777',
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if letter is not None:
        _panel_letter(ax, letter)


def figure_2(lqr_summary=None,
             cartpole_summary=None, walker_summary=None, humanoid_summary=None,
             lqr_midswitch=None,
             cartpole_midswitch=None, walker_midswitch=None,
             humanoid_midswitch=None, output_dir=FIGURES_DIR, savefig=True):
    """Manuscript Figure 2 — 3×4 stack of success, compute, and mid-switch cost.

    Row A: per-seed physical success rate vs r per env.
    Row B: mean compute time per episode vs model mismatch r per env.
    Row C: 1-second rolling cost rate over time at the post-switch factor;
    a dotted vertical line marks the switch step.

    Cols: scalar LQR (theoretical column), cartpole, walker, humanoid balance.
    """
    if not savefig:
        return
    os.makedirs(output_dir, exist_ok=True)
    _compose_figure_2_panels(
        lqr_summary, cartpole_summary, walker_summary, humanoid_summary,
        lqr_midswitch, cartpole_midswitch, walker_midswitch, humanoid_midswitch,
        output_dir + 'fig2_final' + FIG_FMT,
    )


# --------------------------------------------------------------------------- #
# Table and statistics helpers for Figure 2 manuscript reporting              #
# --------------------------------------------------------------------------- #

def _fig2_success(sweep, lab, r):
    """Per-episode physical success array for (sweep, label, r)."""
    sweep_env = sweep['env']
    sweep_ls = sweep.get('last_states') or sweep['sweep_last_states']
    specs = heatmaps.PHYSICAL_SUCCESS[sweep_env]
    return _physical_success_from_last_states(sweep_ls[lab][r], specs)


def print_fig2_table(cartpole_summary=None, walker_summary=None,
                     humanoid_summary=None):
    """Print cost/s ± SE and success-rate table for Figure 2.

    Rows: each env at r=1.0 (matched) and r=mismatch_a (differentiated).
    Columns: Fixed frequent | Fixed infrequent | Adaptive.
    """
    summaries = [
        (cartpole_summary, 'Cartpole',  'cartpole'),
        (walker_summary,   'Walker',    'walker'),
        (humanoid_summary, 'Humanoid',  'humanoid_balance'),
    ]
    col_hdr = ['Fixed frequent', 'Fixed infrequent', 'Adaptive']

    print()
    print('Figure 2 — cost/s and success rate')
    print('-' * 100)
    print(f'{"Env":<12} {"r":>5}' + ''.join(f'  {h:>28}' for h in col_hdr))
    print('-' * 100)

    for sweep, env_display, _env_key in summaries:
        if sweep is None:
            print(f'{env_display:<12}  (no data)')
            continue
        labels = list(sweep['sweep_cost'].keys())
        mismatch_a = sweep.get('mismatch_a')
        rs = [1.0] + ([mismatch_a] if mismatch_a is not None else [])
        for r in rs:
            if r not in sweep['sweep_cost'][labels[0]]:
                continue
            cells = []
            for lab in labels:
                costs = np.asarray(sweep['sweep_cost'][lab][r])
                lens  = np.asarray(sweep['sweep_len'][lab][r])
                cs = costs / lens
                mean_c = cs.mean()
                se_c = cs.std(ddof=1) / np.sqrt(len(cs)) if len(cs) > 1 else 0.0
                pct = 100.0 * _fig2_success(sweep, lab, r).mean()
                cells.append(f'{mean_c:.3f}±{se_c:.3f} ({pct:.0f}%)')
            print(f'{env_display:<12} {r:>5.2f}' + ''.join(f'  {c:>28}' for c in cells))

    print('-' * 100)
    print('Values: mean cost/s ± SE  (success %)')
    print()


def print_fig2_stats(cartpole_summary=None, walker_summary=None,
                     humanoid_summary=None):
    """Print Adaptive vs Fixed-infrequent statistics at mismatch_a per env.

    Reports: cost/s improvement (%), Welch t-test, success rates,
    Fisher's exact test (two-tailed).
    """
    from scipy.stats import ttest_ind, fisher_exact

    summaries = [
        (cartpole_summary, 'Cartpole',  'cartpole'),
        (walker_summary,   'Walker',    'walker'),
        (humanoid_summary, 'Humanoid',  'humanoid_balance'),
    ]

    print()
    print('Figure 2 — Adaptive vs Fixed-infrequent at mismatch_a')
    print('-' * 88)
    print(f'{"Env":<12} {"r":>5}  {"improv%":>9}  {"t-test p":>10}'
          f'  {"succ_adapt":>11}  {"succ_infreq":>12}  {"Fisher p":>10}')
    print('-' * 88)

    for sweep, env_display, _env_key in summaries:
        if sweep is None:
            print(f'{env_display:<12}  (no data)')
            continue
        labels = list(sweep['sweep_cost'].keys())
        mismatch_a = sweep.get('mismatch_a')
        if mismatch_a is None or mismatch_a not in sweep['sweep_cost'][labels[0]]:
            print(f'{env_display:<12}  (mismatch_a not in data)')
            continue

        # labels[1] = Fixed infrequent, labels[2] = Adaptive
        lab_infreq = labels[1]
        lab_adapt  = labels[2]
        r = mismatch_a

        costs_i = np.asarray(sweep['sweep_cost'][lab_infreq][r])
        lens_i  = np.asarray(sweep['sweep_len'][lab_infreq][r])
        costs_a = np.asarray(sweep['sweep_cost'][lab_adapt][r])
        lens_a  = np.asarray(sweep['sweep_len'][lab_adapt][r])
        ci = costs_i / lens_i
        ca = costs_a / lens_a

        improvement = 100.0 * (ci.mean() - ca.mean()) / ci.mean()
        _, p_t = ttest_ind(ci, ca, equal_var=False)

        succ_i = _fig2_success(sweep, lab_infreq, r)
        succ_a = _fig2_success(sweep, lab_adapt, r)
        n_si, n_i = int(succ_i.sum()), len(succ_i)
        n_sa, n_a = int(succ_a.sum()), len(succ_a)
        _, p_f = fisher_exact([[n_sa, n_a - n_sa], [n_si, n_i - n_si]],
                              alternative='two-sided')

        print(f'{env_display:<12} {r:>5.2f}  {improvement:>+8.1f}%  {p_t:>10.4f}'
              f'  {100*succ_a.mean():>10.1f}%  {100*succ_i.mean():>11.1f}%  {p_f:>10.4f}')

    print('-' * 88)
    print('improv% = (Fixed-infreq − Adaptive) / Fixed-infreq × 100')
    print('t-test: two-sample Welch (cost/s); Fisher: two-tailed contingency')
    print()


_ENV_STYLE_KEY = {
    'cartpole':         'cartpole',
    'walker':           'walker',
    'humanoid_balance': 'humanoid',
}


def _draw_cum_trace_panel(ax, sweep, env='cartpole',
                          show_legend=True, show_xlabel=True, show_ylabel=True):
    """Cumulative mean cost/s time series at mismatch_a, mean ± SE across seeds."""
    from configs import ENV_DT
    palette = _FIG2_ENV_STYLES[env]['palette']
    labels  = list(palette.keys())

    sweep_env = sweep.get('env', env)
    dt = ENV_DT.get(sweep_env, ENV_DT['cartpole'])

    for li, lab in enumerate(labels):
        traces = sweep['sweep_cum_traces'][lab]
        if not traces:
            continue
        mat  = np.asarray(traces, dtype=float)   # (n_ep, n_steps-1)
        n_t  = mat.shape[1]
        t    = np.arange(1, n_t + 1) * dt
        mean = mat.mean(axis=0)
        se   = mat.std(axis=0, ddof=1) / np.sqrt(mat.shape[0])
        color  = palette[lab]
        marker = _PARETO_MARKERS[li % len(_PARETO_MARKERS)]
        display = _FIG2_DISPLAY_LABELS[li] if li < len(_FIG2_DISPLAY_LABELS) else lab
        ax.plot(t, mean, color=color, lw=1.3, label=display)
        ax.fill_between(t, np.maximum(mean - se, 0), mean + se,
                        color=color, alpha=0.2, linewidth=0)

    if show_xlabel:
        ax.set_xlabel('Time (s)')
    if show_ylabel:
        ax.set_ylabel('Cumulative cost/s')
    ax.set_ylim(bottom=0)
    if show_legend:
        ax.legend(loc='upper right', fontsize=7)
    ax.grid(True, alpha=0.2)


def _compose_supp_fig2(cartpole_summary, walker_summary, humanoid_summary,
                       output_path):
    """1×3 cumulative cost-rate supplement for Figure 2."""
    panel_w, panel_h = 2.4, 1.95
    fig, axes = plt.subplots(
        1, 3,
        figsize=(panel_w * 3 + 0.3, panel_h),
        layout='constrained',
    )
    mismatch_a_by_env = {}
    pairs = [
        (cartpole_summary, 'cartpole', 'A'),
        (walker_summary,   'walker',   'B'),
        (humanoid_summary, 'humanoid', 'C'),
    ]
    for col, (sweep, env, _letter) in enumerate(pairs):
        ma = sweep.get('mismatch_a') if sweep is not None else None
        title_r = f' (r={ma})' if ma is not None else ''
        axes[col].set_title(_ENV_TITLES[env] + title_r)
        if sweep is None:
            _draw_stub(axes[col], 'cum traces', None)
            continue
        _draw_cum_trace_panel(
            axes[col], sweep, env=env,
            show_legend=(col == 0),
            show_ylabel=(col == 0),
        )
        if col != 0:
            axes[col].tick_params(axis='y', labelleft=False)

    letter_fs = matplotlib.rcParams['axes.titlesize'] * 1.2
    for col, (_, _, lab) in enumerate(pairs):
        axes[col].text(-0.28, 1.04, lab, transform=axes[col].transAxes,
                       fontweight='bold', va='bottom', ha='right', fontsize=letter_fs)

    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def figure_supp2(cartpole_summary=None, walker_summary=None,
                 humanoid_summary=None, output_dir=FIGURES_DIR, savefig=True):
    """Supplement Figure 2 — cumulative cost/s time series at mismatch_a (1×3).

    Shows the running-mean cost rate over the episode at the differentiated
    mismatch level for each env. Parallels Figure 2's mid-switch panel.
    """
    if not savefig:
        return
    os.makedirs(output_dir, exist_ok=True)
    _compose_supp_fig2(
        cartpole_summary, walker_summary, humanoid_summary,
        output_dir + 'fig2_supp' + FIG_FMT,
    )


