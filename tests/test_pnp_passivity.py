"""PNP tap weights must never violate sum|w_k| <= 1 (a passive device cannot
amplify) -- across every training method."""
import numpy as np

from pnp.training import project_passive, train_gradient, train_spsa


def test_projection_shrinks_over_budget_weights():
    w = np.array([0.9, 0.9, 0.9], dtype=complex)
    projected = project_passive(w, enabled=True)
    assert np.sum(np.abs(projected)) <= 1.0 + 1e-12


def test_projection_leaves_under_budget_weights_alone():
    w = np.array([0.1, 0.1], dtype=complex)
    projected = project_passive(w, enabled=True)
    assert np.array_equal(projected, w)


def test_spsa_respects_passivity_on_an_adversarial_objective():
    """An objective that keeps wanting to push weights to infinity (e.g.
    -|w|^2) must still end up passivity-constrained after every SPSA step."""
    def objective(w):
        return -float(np.sum(np.abs(w) ** 2))  # rewards unbounded growth

    rng = np.random.default_rng(1)
    w0 = np.zeros(4, dtype=complex)
    w0[0] = 1.0
    w_final, _ = train_spsa(objective, w0, max_iter=50, step_size=0.5, rng=rng, passive_constraint=True)
    assert np.sum(np.abs(w_final)) <= 1.0 + 1e-9


def test_gradient_respects_passivity_on_an_adversarial_objective():
    def objective(w):
        return -float(np.sum(np.abs(w) ** 2))

    w0 = np.zeros(3, dtype=complex)
    w0[0] = 1.0
    w_final, _ = train_gradient(objective, w0, max_iter=20, step_size=0.5, passive_constraint=True, fd_eps=1e-2)
    assert np.sum(np.abs(w_final)) <= 1.0 + 1e-9
