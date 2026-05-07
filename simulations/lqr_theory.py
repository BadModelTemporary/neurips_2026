"""Scalar-LQR analytic utilities used by the LQR figures.

Restored from mpc_exposition/scripts/shared.py and section8_joint.py after
commit 5f33e2d removed the supplement directory. Styling content from the
original (color constants, apply_style, panel size constants) was dropped
because visualization/style.py already supplies a publication style applied
on import; only the analytic math is retained.

Scalar LQR system: x_{k+1} = a x_k + b u_k
Stage cost: g(x, u) = q x^2 + r u^2
Optimal cost: J*(x) = K* x^2
Riccati equation: K = F(K) = a^2 r K / (r + b^2 K) + q
"""

import numpy as np


DEFAULT_PARAMS = dict(a=1.5, b=1.0, q=1.0, r=1.0)


def riccati_operator(K, a, b, q, r):
    """Apply the Riccati operator F(K) = a^2 r K / (r + b^2 K) + q."""
    return a**2 * r * K / (r + b**2 * K) + q


def riccati_derivative(K, a, b, r):
    """Derivative F'(K) = a^2 r^2 / (r + b^2 K)^2."""
    return a**2 * r**2 / (r + b**2 * K)**2


def optimal_K(a, b, q, r, tol=1e-12, max_iter=10000):
    """Find K* by iterating the Riccati operator to convergence."""
    K = q
    for _ in range(max_iter):
        K_new = riccati_operator(K, a, b, q, r)
        if abs(K_new - K) < tol:
            return K_new
        K = K_new
    raise RuntimeError("Riccati iteration did not converge")


def greedy_gain(K, a, b, r):
    """Greedy policy gain L = -a b K / (r + b^2 K)."""
    return -a * b * K / (r + b**2 * K)


def closed_loop_eigenvalue(K, a, b, r):
    """Closed-loop eigenvalue lambda = a + b L = a r / (r + b^2 K)."""
    return a * r / (r + b**2 * K)


def policy_cost(L, a, b, q, r):
    """True cost coefficient K_L of linear policy mu(x) = L x.

    Solves K = (a + bL)^2 K + q + r L^2, giving
    K_L = (q + r L^2) / (1 - (a + bL)^2).
    Returns inf if the policy is unstable.
    """
    lam = a + b * L
    if abs(lam) >= 1:
        return np.inf
    return (q + r * L**2) / (1 - lam**2)


def newton_step(K, a, b, q, r):
    """One Newton step on K = F(K).

    Computes the greedy gain from K, then returns the true cost
    of that greedy policy, which equals the Newton step output.
    """
    L = greedy_gain(K, a, b, r)
    return policy_cost(L, a, b, q, r)


def value_iteration(K0, a, b, q, r, n_steps):
    """Run n_steps of value iteration from K0. Returns array of length n_steps+1."""
    Ks = [K0]
    K = K0
    for _ in range(n_steps):
        K = riccati_operator(K, a, b, q, r)
        Ks.append(K)
    return np.array(Ks)


def newton_iteration(K0, a, b, q, r, n_steps):
    """Run n_steps of Newton iteration from K0. Returns array of length n_steps+1."""
    Ks = [K0]
    K = K0
    for _ in range(n_steps):
        K = newton_step(K, a, b, q, r)
        if np.isinf(K):
            Ks.append(K)
            break
        Ks.append(K)
    return np.array(Ks)


def bellman_operator_on_cost(V_coeffs, a, b, q, r, x_grid):
    """Apply the Bellman operator to a quadratic cost V(x) = V_coeff * x^2.

    For each x, minimizes g(x,u) + V(a x + b u) over u. Returns the resulting
    cost evaluated on x_grid plus the new coefficient.

    V_coeffs: scalar coefficient so V(x) = V_coeffs * x^2
    """
    # Optimal u for given x: u* = -a b V_coeffs / (r + b^2 V_coeffs) * x
    L = -a * b * V_coeffs / (r + b**2 * V_coeffs)
    # (TV)(x) = (q + r L^2 + V_coeffs (a + bL)^2) x^2
    TV_coeff = q + r * L**2 + V_coeffs * (a + b * L)**2
    return TV_coeff * x_grid**2, TV_coeff


def multistep_eigenvalue(K_terminal, a, b, q, r, ell):
    """Closed-loop eigenvalue after ell-step lookahead from K_terminal.

    Applies ell-1 value iterations then computes the greedy eigenvalue.
    For ell=1, this is just the eigenvalue from K_terminal directly.
    """
    K = K_terminal
    for _ in range(ell - 1):
        K = riccati_operator(K, a, b, q, r)
    return closed_loop_eigenvalue(K, a, b, r)


def multistep_lookahead_cost(K_terminal, a, b, q, r, ell):
    """Cost coefficient after ell-step lookahead with terminal cost K_terminal.

    Performs ell-1 value iterations then one Newton step. Returns the cost
    coefficient of the resulting policy.
    """
    K = K_terminal
    for _ in range(ell - 1):
        K = riccati_operator(K, a, b, q, r)
    return newton_step(K, a, b, q, r)


def wrong_riccati(K, a_hat, b_hat, q, r):
    """Riccati operator under the wrong model."""
    return a_hat**2 * r * K / (r + b_hat**2 * K) + q


def true_cost_of_lookahead(ell, K0, a_hat, b_hat, a_true, b_true, q, r):
    """True cost of ell-step lookahead under model mismatch.

    The agent applies ell-1 value iterations using the wrong Riccati operator,
    then evaluates the greedy gain from the wrong model under the true dynamics.
    """
    K = K0
    for _ in range(ell - 1):
        K = wrong_riccati(K, a_hat, b_hat, q, r)
    L = -a_hat * b_hat * K / (r + b_hat**2 * K)
    lam = a_true + b_true * L
    if abs(lam) >= 1:
        return np.inf
    return (q + r * L**2) / (1 - lam**2)


def _joint_eigenvalue(ell, tau, a_true, b_true, a_hat, b_hat, q, r, K_tilde=0.0):
    """Joint eigenvalue A_tau(ell): coarse expansion under (ell, tau) lookahead.

    Applies ell-1 wrong-model Riccati iterations, computes the greedy gain,
    then evaluates the closed-form coarse eigenvalue over tau open-loop steps
    under the true dynamics.
    """
    # Iterate the wrong-model Riccati operator ell-1 times from K_tilde
    K = K_tilde
    for _ in range(ell - 1):
        K = wrong_riccati(K, a_hat, b_hat, q, r)

    # Greedy gain from the wrong model and predicted closed-loop eigenvalue
    L_hat = -a_hat * b_hat * K / (r + b_hat**2 * K)
    lam_hat = a_hat + b_hat * L_hat

    # Coarse eigenvalue under the true dynamics over tau steps
    if abs(a_true - lam_hat) < 1e-12:
        A = a_true**tau + b_true * L_hat * tau * a_true**(tau - 1)
    else:
        A = a_true**tau + b_true * L_hat * (a_true**tau - lam_hat**tau) / (a_true - lam_hat)
    return A
