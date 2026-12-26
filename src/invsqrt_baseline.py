# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""Reference baseline circuit for Benchmark I (invsqrt), matching arXiv:2610.23832.

Follows Appendix B:
1. Unary leading-zero-pair count s (n_p qubits) and cyclic-rotation normalization.
2. 4-entry QROM over top 3 bits of x_norm loading Rubin et al. (2024) cubic coeffs.
3. In-place Horner evaluation with 17-bit coeffs and 14-bit dx.
4. One Newton-Raphson step: y0^2 (28b), z = 3 - x_norm * y0^2 (30b), p = y0 * z (30b).
5. Unary left shift y1 = p << s (30 + n_p qubits), Z_POW phasing, reverse uncompute.
"""

from __future__ import annotations

import math
import kickmix as km

A_COEFFS = (
    0.99994132489119882162,
    0.49609891915903542303,
    0.33261112772430493331,
    0.14876762006038398086,
)
B_COEFFS = (
    0.81648515205385221995,
    0.27136515484240234115,
    0.12756148214815175348,
    0.044753028579153842218,
)


def _scaled_int_coeffs(base: tuple[float, ...], m_scale: int, frac_bits: int) -> tuple[int, ...]:
    scale = 1 << frac_bits
    return tuple(round((base[i] / (2.0 ** ((2 * i + 1) * m_scale / 2.0))) * scale) for i in range(4))


def _row_mul_sub(b: km.CircuitBuilder, a: km.array, d_bits: list, target: km.array, scratch: km.array,
                 *, a_frac: int, d_frac: int, t_frac: int, subtract: bool = True) -> None:
    """In-place target -= T(a * d) (or +=), truncating below target's LSB (2^-t_frac).

    Bit a[i] has weight 2^(i - a_frac); bit d_bits[j] has weight 2^(j - d_frac).
    Product bit lands at target position k = (i - a_frac) + (j - d_frac) + t_frac.
    """
    n_a = len(a)
    n_t = len(target)
    for j, dj in enumerate(d_bits):
        shift = (j - d_frac) + t_frac - a_frac
        # We need 0 <= i + shift < n_t and 0 <= i < n_a
        i_lo = max(0, -shift)
        i_hi = min(n_a, n_t - shift)
        if i_lo >= i_hi:
            continue
        k_lo = i_lo + shift
        width = i_hi - i_lo
        row_a = a[i_lo:i_hi]
        row_s = scratch[:width]
        b.init_and(dj, row_a, row_s)
        if subtract:
            b.isub(row_s, target=target[k_lo:n_t])
        else:
            b.iadd(row_s, target=target[k_lo:n_t])
        b.del_and(dj, row_a, row_s)


def _square_truncated(b: km.CircuitBuilder, y: km.array, out: km.array, scratch: km.array,
                      *, y_frac: int, out_frac: int, reverse: bool = False) -> None:
    """Accumulate (or uncompute) T(y^2) into out (which starts/ends at 0)."""
    n_y = len(y)
    n_o = len(out)
    # Cross terms: 2 * y[i] * y[j] for i < j, weight 2^(i + j + 1 - 2*y_frac)
    if not reverse:
        for i in range(n_y):
            k = 2 * i - 2 * y_frac + out_frac
            if 0 <= k < n_o:
                b.cx(y[i], out[k])
        for i in range(n_y):
            shift = i + 1 - 2 * y_frac + out_frac
            j_lo = max(i + 1, -shift)
            j_hi = min(n_y, n_o - shift)
            if j_lo >= j_hi:
                continue
            k_lo = j_lo + shift
            width = j_hi - j_lo
            row_y = y[j_lo:j_hi]
            row_s = scratch[:width]
            b.init_and(y[i], row_y, row_s)
            b.iadd(row_s, target=out[k_lo:n_o])
            b.del_and(y[i], row_y, row_s)
    else:
        for i in range(n_y - 1, -1, -1):
            shift = i + 1 - 2 * y_frac + out_frac
            j_lo = max(i + 1, -shift)
            j_hi = min(n_y, n_o - shift)
            if j_lo >= j_hi:
                continue
            k_lo = j_lo + shift
            width = j_hi - j_lo
            row_y = y[j_lo:j_hi]
            row_s = scratch[:width]
            b.init_and(y[i], row_y, row_s)
            b.isub(row_s, target=out[k_lo:n_o])
            b.del_and(y[i], row_y, row_s)
        for i in range(n_y):
            k = 2 * i - 2 * y_frac + out_frac
            if 0 <= k < n_o:
                b.cx(y[i], out[k])


def build_invsqrt_baseline(n_p: int = 10) -> km.Circuit:
    """Build the arXiv:2610.23832 reference baseline circuit for given n_p."""
    b = km.CircuitBuilder()
    w = 2 * n_p + 2
    x = b.create_quantum_register(w, "x")
    f = b.alloc_qubits(n_p)  # unary shift flags
    coeff_bits = 17
    dx_bits_n = min(14, w - 2)
    y2_bits = 28
    z_bits = 30
    p_bits = 30
    y1_bits = p_bits + n_p

    c = [b.alloc_qubits(coeff_bits) for _ in range(4)]
    dx_hi = b.alloc_qubits(1)[0]
    y2 = b.alloc_qubits(y2_bits)
    z = b.alloc_qubits(z_bits)
    y1 = b.alloc_qubits(y1_bits)
    scratch = b.alloc_qubits(30)

    # Note: x_norm has implicit fixed point at bit 2*n_p (top 2 bits are integer part in {1,2,3}).
    x_frac = 2 * n_p

    # Stage 1: Normalize x by shifting left pairs of leading zeros.
    for k in range(n_p):
        b.x(x[w - 2])
        b.x(x[w - 1])
        b.init_and(x[w - 2], x[w - 1], f[k])
        b.x(x[w - 2])
        b.x(x[w - 1])
        even_lane = km.array([x[i] for i in range(2 * k, w, 2)])
        odd_lane = km.array([x[i] for i in range(2 * k + 1, w, 2)])
        b.left_rotate(even_lane, 1, control=f[k])
        b.left_rotate(odd_lane, 1, control=f[k])

    # Stage 2: 4-entry QROM indexed by (x[w-1], x[w-2], x[w-3])
    # Cases:
    #  b_top=1, b_mid=0 => [2,3): A scaled by m=1
    #  b_top=1, b_mid=1 => [3,4): B scaled by m=1
    #  b_top=0 (b_mid=1), b_lo=0 => [1,1.5): A scaled by m=0
    #  b_top=0 (b_mid=1), b_lo=1 => [1.5,2): B scaled by m=0
    ca0 = _scaled_int_coeffs(A_COEFFS, 0, coeff_bits)
    cb0 = _scaled_int_coeffs(B_COEFFS, 0, coeff_bits)
    ca1 = _scaled_int_coeffs(A_COEFFS, 1, coeff_bits)
    cb1 = _scaled_int_coeffs(B_COEFFS, 1, coeff_bits)
    # Build 8-entry table indexed by addr = x[w-3..w-1] (bits 0,1,2)
    tables = [[0] * 8 for _ in range(4)]
    for b2 in (0, 1):
        for b1 in (0, 1):
            for b0 in (0, 1):
                idx = b0 | (b1 << 1) | (b2 << 2)
                if b2 == 1 and b1 == 0:
                    vals = ca1
                elif b2 == 1 and b1 == 1:
                    vals = cb1
                elif b2 == 0 and b1 == 1 and b0 == 0:
                    vals = ca0
                elif b2 == 0 and b1 == 1 and b0 == 1:
                    vals = cb0
                else:
                    vals = ca0
                for ci in range(4):
                    tables[ci][idx] = vals[ci]
    addr = km.array([x[w - 3], x[w - 2], x[w - 1]])
    for ci in range(4):
        b.init_lookup(table=tables[ci], address=addr, target=c[ci])

    # dx_hi = x[w-1] & x[w-3] (0.5s place bit of dx)
    b.init_and(x[w - 1], x[w - 3], dx_hi)
    # dx bits: from lowest (w - 2 - dx_bits_n) up to dx_hi at weight 2^-1
    # x[w-3] has weight 2^-1, x[w-4] has weight 2^-2, ...
    dx_list = [x[w - 2 - dx_bits_n + t] for t in range(dx_bits_n - 1)] + [dx_hi]
    dx_frac = dx_bits_n  # dx_list[-1] has weight 2^-1 = 2^(dx_bits_n-1 - dx_bits_n)

    # In-place Horner: c2 -= c3*dx; c1 -= c2*dx; c0 -= c1*dx
    _row_mul_sub(b, c[3], dx_list, c[2], scratch, a_frac=coeff_bits, d_frac=dx_frac, t_frac=coeff_bits, subtract=True)
    _row_mul_sub(b, c[2], dx_list, c[1], scratch, a_frac=coeff_bits, d_frac=dx_frac, t_frac=coeff_bits, subtract=True)
    _row_mul_sub(b, c[1], dx_list, c[0], scratch, a_frac=coeff_bits, d_frac=dx_frac, t_frac=coeff_bits, subtract=True)
    y0 = c[0]

    # Stage 3: Newton-Raphson
    # y2 = T(y0^2), 28 fractional bits
    _square_truncated(b, y0, y2, scratch, y_frac=coeff_bits, out_frac=y2_bits, reverse=False)
    # z = T(x_norm * y2), 28 fractional bits + 2 int bits = 30 bits
    _row_mul_sub(b, y2, list(x), z, scratch, a_frac=y2_bits, d_frac=x_frac, t_frac=y2_bits, subtract=False)
    # z = 3 - z in two's complement
    b.x(z)
    b.iadd((3 << y2_bits) + 1, target=z)
    # p = T(y0 * z), into y1[:p_bits], 29 fractional bits (since p = 2/sqrt(x_norm))
    _row_mul_sub(b, z, list(y0), y1[:p_bits], scratch, a_frac=y2_bits, d_frac=coeff_bits, t_frac=29, subtract=False)

    # Shift y1 left by s (unary f[k])
    for k in range(n_p):
        b.left_rotate(y1[k:k + p_bits + 1], 1, control=f[k])

    # Stage 4: Phase kickback by 1/sqrt(x) = p * 2^(s - n_p - 1)
    # Wait: x_norm = x * 2^(2s - 2*n_p). So 1/sqrt(x) = (1/sqrt(x_norm)) * 2^(s - n_p).
    # p ≈ 2 / sqrt(x_norm) has p_frac = 29, so p[j] has value 2^(j - 29) = 2 * 2^(j - 29) / 2 -> 2^(j - 30) for 1/sqrt(x_norm).
    # After shifting left by s, y1[j] represents 2^(j - 30 - n_p) turns!
    # In kickmix z_pow takes half-turns (1 turn = 2 half-turns), so exponent = 2^(j - 29 - n_p)!
    F_frac = 30 + n_p
    for j in range(y1_bits):
        exp = j - F_frac + 1  # in half-turns
        if exp < 1:  # integer turns are trivial (phase 0)
            from fractions import Fraction
            if exp >= 0:
                b.z_pow(y1[j], 1 << exp)
            else:
                b.z_pow(y1[j], Fraction(1, 1 << (-exp)))

    # Stage 5: Reverse uncomputation
    for k in range(n_p - 1, -1, -1):
        b.right_rotate(y1[k:k + p_bits + 1], 1, control=f[k])

    _row_mul_sub(b, z, list(y0), y1[:p_bits], scratch, a_frac=y2_bits, d_frac=coeff_bits, t_frac=29, subtract=True)
    b.isub((3 << y2_bits) + 1, target=z)
    b.x(z)
    _row_mul_sub(b, y2, list(x), z, scratch, a_frac=y2_bits, d_frac=x_frac, t_frac=y2_bits, subtract=True)
    _square_truncated(b, y0, y2, scratch, y_frac=coeff_bits, out_frac=y2_bits, reverse=True)

    _row_mul_sub(b, c[1], dx_list, c[0], scratch, a_frac=coeff_bits, d_frac=dx_frac, t_frac=coeff_bits, subtract=False)
    _row_mul_sub(b, c[2], dx_list, c[1], scratch, a_frac=coeff_bits, d_frac=dx_frac, t_frac=coeff_bits, subtract=False)
    _row_mul_sub(b, c[3], dx_list, c[2], scratch, a_frac=coeff_bits, d_frac=dx_frac, t_frac=coeff_bits, subtract=False)
    b.del_and(x[w - 1], x[w - 3], dx_hi)
    for ci in range(4):
        b.del_lookup(table=tables[ci], address=addr, target=c[ci])

    for k in range(n_p - 1, -1, -1):
        even_lane = km.array([x[i] for i in range(2 * k, w, 2)])
        odd_lane = km.array([x[i] for i in range(2 * k + 1, w, 2)])
        b.right_rotate(even_lane, 1, control=f[k])
        b.right_rotate(odd_lane, 1, control=f[k])
        b.x(x[w - 2])
        b.x(x[w - 1])
        b.del_and(x[w - 2], x[w - 1], f[k])
        b.x(x[w - 2])
        b.x(x[w - 1])

    return b.finish_circuit()


if __name__ == "__main__":
    import os
    from verifiers import ProblemSpecInvSqrt, verify_invsqrt
    os.makedirs("artifacts", exist_ok=True)
    c6 = build_invsqrt_baseline(n_p=6)
    c6.to_file("artifacts/invsqrt_baseline_np6.kmb")
    st6 = c6.operation_statistics()
    print(f"n_p=6: Q={c6.num_qubits}, Toff={st6.num_toffoli_like}, ops={len(c6)}, z_pow={st6.z_pow_clifford_hierarchy_counts}")
    r6 = verify_invsqrt("artifacts/invsqrt_baseline_np6.kmb", ProblemSpecInvSqrt.for_n_p(6, shots_per_x=1), max_workers=4, exact_single_shot=True)
    print("n_p=6 verify:", {k: v for k, v in r6.items() if k != "circuit_sha256"})

    c10 = build_invsqrt_baseline(n_p=10)
    c10.to_file("artifacts/invsqrt_baseline_np10.kmb")
    st10 = c10.operation_statistics()
    print(f"n_p=10: Q={c10.num_qubits}, Toff={st10.num_toffoli_like}, ops={len(c10)}, z_pow={st10.z_pow_clifford_hierarchy_counts}")
    r10 = verify_invsqrt("artifacts/invsqrt_baseline_np10.kmb", ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1), max_workers=8, exact_single_shot=True)
    print("n_p=10 verify:", {k: v for k, v in r10.items() if k != "circuit_sha256"})
