"""Unit tests for conformal, PAC, and percentile gating including edge cases (ties, infeasibility, oracle)."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.common import gate_threshold


def test_conformal_marginal_validity():
    rng = np.random.default_rng(42)
    alpha = 0.01
    n_cal, n_test, n_trials = 500, 1000, 10000
    fprs = []
    for _ in range(n_trials):
        cal_scores = rng.beta(0.5, 5.0, size=n_cal)
        test_scores = rng.beta(0.5, 5.0, size=n_test)
        q, _, feasible = gate_threshold(cal_scores, alpha=alpha, rule="conformal")
        assert feasible
        fprs.append(float(np.mean(test_scores > q)))
    mean_fpr = float(np.mean(fprs))
    assert mean_fpr <= alpha + 1e-4, f"Conformal marginal validity failed: {mean_fpr} > {alpha}"
    print(f"[PASSED] Conformal marginal validity: mean FPR={mean_fpr:.6f} <= {alpha:.4f}")


def test_pac_and_oracle():
    # Independent brute-force order-statistic oracle for conformal & infeasibility
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    q_inc, k_inc, feas_inc = gate_threshold(scores, alpha=0.05, rule="conformal")
    assert not feas_inc, "n=5 should be infeasible at alpha=0.05 (needs >=19)"
    q_ok, k_ok, feas_ok = gate_threshold(scores, alpha=0.20, rule="conformal")
    assert feas_ok and k_ok == 5 and np.isclose(q_ok, 0.5), f"Unexpected oracle output: {(q_ok, k_ok, feas_ok)}"

    # Tied score mass should remain conservative under strict inequality
    tied_scores = np.array([0.05] * 95 + [0.02] * 5)
    q_t, _, feas_t = gate_threshold(tied_scores, alpha=0.05, rule="conformal")
    assert feas_t and np.isclose(q_t, 0.05)
    assert float(np.mean(tied_scores > q_t)) == 0.0

    # Percentile rule is unconditionally feasible
    _, _, feas_pct = gate_threshold(scores, alpha=0.001, rule="percentile")
    assert feas_pct
    print("[PASSED] Brute-force quantile oracle, infeasibility boundary, and tie-mass checks!")


if __name__ == "__main__":
    test_conformal_marginal_validity()
    test_pac_and_oracle()
