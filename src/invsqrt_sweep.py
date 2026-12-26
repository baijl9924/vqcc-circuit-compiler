# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""Precision, polynomial-degree, and lookup-table trade-off sweep for invsqrt.

Evaluates minimax (Remez / Chebyshev) piecewise polynomial approximations of
1/sqrt(u) on [1, 4) (or [1, 2) with parity bit) and estimates Toffoli * Qubits.
"""

from __future__ import annotations

import math
import numpy as np


def chebyshev_poly_coeffs(deg: int, a: float, b: float) -> np.ndarray:
    """Power-basis coefficients in d = u - a on [a, b] via Chebyshev interpolation."""
    n = deg + 1
    k = np.arange(n)
    # Chebyshev nodes on [-1, 1] mapped to [0, b-a]
    t = 0.5 * (b - a) * (1.0 - np.cos((2 * k + 1) * math.pi / (2 * n)))
    y = 1.0 / np.sqrt(a + t)
    # Fit polynomial in t = u - a
    V = np.vander(t, N=n, increasing=True)
    return np.linalg.solve(V, y)


def minimax_poly_error(deg: int, a: float, b: float) -> tuple[np.ndarray, float]:
    """Quick Remez-like weighted minimax fit for relative error |(P(u) - 1/sqrt(u)) * sqrt(u)|."""
    # Sample densely on [0, b-a] and run iterative reweighted Chebyshev (IRLS / Lawson) or linear prog
    from scipy.optimize import linprog
    n = deg + 1
    dt = np.linspace(0.0, b - a, 129)
    u = a + dt
    w = np.sqrt(u)
    inv_sqrt = 1.0 / w
    # Variables: c_0..c_deg, eps (minimize eps)
    # Scale d^j by (b-a)^(-j) for conditioning
    L = b - a
    s = dt / L
    A_pos = np.column_stack([w * (s ** j) for j in range(n)])
    A_ub = np.vstack([
        np.hstack([A_pos, -np.ones((len(dt), 1))]),
        np.hstack([-A_pos, -np.ones((len(dt), 1))]),
    ])
    b_ub = np.concatenate([w * inv_sqrt, -w * inv_sqrt])
    c_obj = np.zeros(n + 1)
    c_obj[-1] = 1.0
    bounds = [(None, None)] * n + [(0.0, None)]
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    coeffs_s = res.x[:n]
    coeffs = np.array([coeffs_s[j] / (L ** j) for j in range(n)])
    # Evaluate on finer grid
    dt_fine = np.linspace(0.0, b - a, 2049)
    uf = a + dt_fine
    p = sum(coeffs[j] * (dt_fine ** j) for j in range(n))
    rel_err = float(np.max(np.abs(p - 1.0 / np.sqrt(uf)) * np.sqrt(uf)))
    return coeffs, rel_err


def main():
    print("Minimax relative error on worst interval [1, 1+Delta] inside [1, 2) (using 1 parity bit):")
    print(f"{'deg':>3} {'m':>3} {'entries(2*2^m)':>14} {'max_rel_err':>12} {'bits(-log2)':>12} {'approx_QROM_T':>14}")
    for deg in (1, 2, 3, 4):
        for m in range(1, 12):
            entries_half = 1 << m
            L = 1.0 / entries_half
            _, err = minimax_poly_error(deg, 1.0, 1.0 + L)
            bits = -math.log2(max(err, 1e-30))
            if 22.0 <= bits <= 34.0:
                print(f"{deg:3d} {m:3d} {2*entries_half:14d} {err:12.3e} {bits:12.2f} {2*entries_half:14d}")


if __name__ == "__main__":
    main()
