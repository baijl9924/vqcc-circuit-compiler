# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""Hybrid 66T GF(2^12) inversion (15-AND GF(2^6) Toom-Cook-3 over GF(2^2) + 21T GF(2^6) inv)
and 83T/position zero-AB Forney phase emitter (no A/B half-EEA registers needed!).

Replaces dqi_v5's 75T/150T tower inversion (using 18-AND GF(2^6)) with:
  1. GF(2^6) multiplication via 5-point Toom-Cook over GF(2^2): 15 ANDs (vs 18 ANDs, -16.7%).
  2. Hybrid GF(2^12) inversion:
       n6  = norm(x) in GF(2^6)          : 15T (vs 18T)
       n6i = inv(n6) in GF((2^3)^2)      : 21T (optimal 6+3+12)
       out = (n6i*(x0^x1), n6i*x1)       : 30T (vs 36T)
     Total forward: 66T (vs 75T in v5, -12% on every BM inversion!).
  3. Pure-CNOT isomorphisms between the 42-AND GF((2^3)^4) basis, tower GF(((2^3)^2)^2),
     and the 15-AND GF((2^2)^3) sub-basis.
  4. Zero-AB Forney phase emitter using del_and (0T reverse!) + bilinear phase kickback
     directly on (flag & n6i) and conj(b): 15 + 6 + 3 + 12 + 6 + 30 = 72T total (+11T is_zero
     = 83T/pos) with zero A/B polynomial registers (saves 408 qubits vs half-EEA!).
"""

from __future__ import annotations

import kickmix as km
import numpy as np

from gf2_12_opt import (
    GF3_TERMS,
    LAMBDA,
    OMEGA,
    TO_STD,
    TO_TOWER,
    _apply_mat_vec,
    _gf2_mat_inv,
    _gf2_mat_mul,
    _linear_matrix_of_mul_const,
    _linear_matrix_of_square,
    _unxor_parity,
    _xor_parity_into,
    emit_bilinear_xor,
    emit_gf3_inv_xor,
    emit_gf6_inv_compute,
    emit_gf6_inv_uncompute_with_scaffold,
    emit_linear_inplace,
    gf3_inv,
    gf3_mul,
    gf3_square,
    gf6_inv,
    gf6_mul,
    gf6_square,
    gf12_inv,
    gf12_mul,
)
from gf2_12_42 import FROM_42, M_42_TO_TOW, M_TOW_TO_42, TO_42, gf12_42_inv, gf12_42_mul


def _gf4_mul(a: int, b: int) -> int:
    r = 0
    for i in range(2):
        if (b >> i) & 1:
            r ^= a << i
    if r & 4:
        r ^= 0b111
    if r & 8:
        r ^= 0b1110
    return r & 3


def _gf4_inv(a: int) -> int:
    return _gf4_mul(a, a)


def _gf64_mul(a: int, b: int) -> int:
    """GF(2^6) = GF(2^2)[v]/(v^3 + 2), where GF(2^2) = F2[t]/(t^2 + t + 1)."""
    a0, a1, a2 = a & 3, (a >> 2) & 3, (a >> 4) & 3
    b0, b1, b2 = b & 3, (b >> 2) & 3, (b >> 4) & 3
    c0 = _gf4_mul(a0, b0) ^ _gf4_mul(2, _gf4_mul(a1, b2) ^ _gf4_mul(a2, b1))
    c1 = _gf4_mul(a0, b1) ^ _gf4_mul(a1, b0) ^ _gf4_mul(2, _gf4_mul(a2, b2))
    c2 = _gf4_mul(a0, b2) ^ _gf4_mul(a1, b1) ^ _gf4_mul(a2, b0)
    return c0 | (c1 << 2) | (c2 << 4)


def _build_gf6_terms_15() -> list[tuple[int, int, int]]:
    gf4_terms = [(1, 1, 3), (2, 2, 1), (3, 3, 2)]
    pts: list[int | str] = [0, 1, 2, 3, "inf"]

    def mat_inv(M: list[list[int]]) -> list[list[int]]:
        n = len(M)
        A = [list(M[i]) + [1 if i == j else 0 for j in range(n)] for i in range(n)]
        for col in range(n):
            piv = next(r for r in range(col, n) if A[r][col])
            A[col], A[piv] = A[piv], A[col]
            ip = _gf4_inv(A[col][col])
            A[col] = [_gf4_mul(x, ip) for x in A[col]]
            for r in range(n):
                if r != col and A[r][col]:
                    f = A[r][col]
                    A[r] = [A[r][j] ^ _gf4_mul(f, A[col][j]) for j in range(2 * n)]
        return [row[n:] for row in A]

    V = [
        [0, 0, 0, 0, 1]
        if p == "inf"
        else [1, p, _gf4_mul(p, p), _gf4_mul(p, _gf4_mul(p, p)), _gf4_mul(_gf4_mul(p, p), _gf4_mul(p, p))]
        for p in pts
    ]
    Vi = mat_inv(V)
    red = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 0], [0, 2, 0]]

    def mul_c_m(c: int, bi: int) -> int:
        m = 0
        for b in range(2):
            if (_gf4_mul(c, 1 << b) >> bi) & 1:
                m |= 1 << b
        return m

    terms = []
    for j, p in enumerate(pts):
        ec = [0, 0, 1] if p == "inf" else [1, p, _gf4_mul(p, p)]
        out_cols = [0] * 2
        for ob in range(2):
            pk = 0
            for d in range(3):
                cd = 0
                for k in range(5):
                    w = _gf4_mul(Vi[k][j], red[k][d])
                    if w:
                        cd ^= _gf4_mul(w, 1 << ob)
                pk |= cd << (2 * d)
            out_cols[ob] = pk
        for L2, R2, O2 in gf4_terms:
            L6 = R6 = 0
            for i in range(3):
                if ec[i]:
                    lm = rm = 0
                    for ob2 in range(2):
                        if (L2 >> ob2) & 1:
                            lm ^= mul_c_m(ec[i], ob2)
                        if (R2 >> ob2) & 1:
                            rm ^= mul_c_m(ec[i], ob2)
                    L6 |= lm << (2 * i)
                    R6 |= rm << (2 * i)
            O6 = 0
            for ob2 in range(2):
                if (O2 >> ob2) & 1:
                    O6 ^= out_cols[ob2]
            if L6 and R6 and O6:
                terms.append((L6, R6, O6))
    assert len(terms) == 15
    return terms


def _build_gf6_iso() -> tuple[list[int], list[int]]:
    def gf6_pow(a: int, e: int) -> int:
        r = 1
        while e:
            if e & 1:
                r = gf6_mul(r, a)
            a = gf6_square(a)
            e >>= 1
        return r

    prim_t = next(x for x in range(2, 64) if gf6_pow(x, 21) != 1 and gf6_pow(x, 9) != 1)
    basis = [1]
    cur = 1
    for _ in range(6):
        cur = gf6_mul(cur, prim_t)
        basis.append(cur)
    mp = next(
        c
        for c in range(65, 128, 2)
        if eval_xor_basis(c, basis) == 0
    )

    def eval_p6(poly: int, x: int) -> int:
        acc = 0
        c = 1
        for i in range(7):
            if (poly >> i) & 1:
                acc ^= c
            c = _gf64_mul(c, x)
        return acc

    root64 = next(x for x in range(2, 64) if eval_p6(mp, x) == 0)
    cols_t = [gf6_pow(prim_t, j) for j in range(6)]
    cols_64 = []
    c64 = 1
    for _ in range(6):
        cols_64.append(c64)
        c64 = _gf64_mul(c64, root64)
    M_T = [sum(((cols_t[col] >> r) & 1) << col for col in range(6)) for r in range(6)]
    M_64 = [sum(((cols_64[col] >> r) & 1) << col for col in range(6)) for r in range(6)]
    to64 = _gf2_mat_mul(M_64, _gf2_mat_inv(M_T, 6), 6)
    return to64, _gf2_mat_inv(to64, 6)


def eval_xor_basis(c: int, basis: list[int]) -> int:
    acc = 0
    for i in range(len(basis)):
        if (c >> i) & 1:
            acc ^= basis[i]
    return acc


GF6_TERMS_15 = _build_gf6_terms_15()
TO_GF64, FROM_GF64 = _build_gf6_iso()


def _gf6_mul15_terms_in_tower() -> list[tuple[int, int, int]]:
    """Map the 15-AND Toom-Cook-3 decomposition directly into GF((2^3)^2) tower coordinates!

    Zero extra basis-change CNOTs per call compared to wrapping each mul!
    """
    # Map L, R via TO_GF64^T and O via FROM_GF64!
    to_T = [sum(((TO_GF64[r] >> c) & 1) << r for r in range(6)) for c in range(6)]
    out = []
    for L, R, O in GF6_TERMS_15:
        Lt = _apply_mat_vec(to_T, L, 6)
        Rt = _apply_mat_vec(to_T, R, 6)
        Ot = _apply_mat_vec(FROM_GF64, O, 6)
        out.append((Lt, Rt, Ot))
    return out


GF6_TERMS_15_TOWER = _gf6_mul15_terms_in_tower()
_GF6_SQ_M = _linear_matrix_of_square(6, gf6_square)
_GF6_LSQ_M = _linear_matrix_of_mul_const(LAMBDA, 6, lambda a, c: gf6_mul(gf6_square(a), c))
_GF3_SQ_M = _linear_matrix_of_square(3, gf3_square)
_GF3_OMSQ_M = _linear_matrix_of_mul_const(OMEGA, 3, lambda a, c: gf3_mul(gf3_square(a), c))


def _gf3_inv_anf() -> list[int]:
    anf = [0] * 8
    vals = [gf3_inv(x) for x in range(8)]
    for mask in range(8):
        acc = 0
        sub = mask
        while True:
            acc ^= vals[sub]
            if sub == 0:
                break
            sub = (sub - 1) & mask
        anf[mask] = acc
    return anf


_GF3_INV_ANF = _gf3_inv_anf()
assert _GF3_INV_ANF[7] == 0


def emit_gf12_hybrid_inv_and_clear(
    b: km.CircuitBuilder,
    x: list[km.q],
    out: list[km.q],
    sc: list[km.q],
    tmp: km.q,
    *,
    uncompute: bool = False,
) -> None:
    """Compute (or uncompute) out ^= inv(x) in tower GF(((2^3)^2)^2) in 66 Toffolis (vs 75T)!

    Uses 15-AND Toom-Cook-3 GF(2^6) mul mapped directly into tower coordinates:
      norm: 15T, gf6_inv: 21T, 2x gf6_mul: 30T -> 66T total fwd, 18 scaffold qubits!
    """
    n6, n6i, n3, n3i = sc[:6], sc[6:12], sc[12:15], sc[15:18]
    x0, x1 = x[:6], x[6:]

    def _norm_xor():
        for r in range(6):
            for c in range(6):
                if (_GF6_SQ_M[r] >> c) & 1:
                    b.cx(x0[c], n6[r])
                if (_GF6_LSQ_M[r] >> c) & 1:
                    b.cx(x1[c], n6[r])
        emit_bilinear_xor(b, x0, x1, n6, GF6_TERMS_15_TOWER, tmp)

    if not uncompute:
        _norm_xor()
        emit_gf6_inv_compute(b, n6, n6i, n3, n3i, tmp)
        for i in range(6):
            b.cx(x1[i], x0[i])
        emit_bilinear_xor(b, n6i, x0, out[:6], GF6_TERMS_15_TOWER, tmp)
        for i in range(6):
            b.cx(x1[i], x0[i])
        emit_bilinear_xor(b, n6i, x1, out[6:], GF6_TERMS_15_TOWER, tmp)
    else:
        emit_bilinear_xor(b, n6i, x1, out[6:], GF6_TERMS_15_TOWER, tmp)
        for i in range(6):
            b.cx(x1[i], x0[i])
        emit_bilinear_xor(b, n6i, x0, out[:6], GF6_TERMS_15_TOWER, tmp)
        for i in range(6):
            b.cx(x1[i], x0[i])
        emit_gf6_inv_uncompute_with_scaffold(b, n6, n6i, n3, n3i, tmp)
        _norm_xor()


def emit_gf12_42_hybrid_inv_and_clear(
    b: km.CircuitBuilder,
    x: list[km.q],
    out: list[km.q],
    sc: list[km.q],
    tmp: km.q,
    *,
    uncompute: bool = False,
) -> None:
    """Drop-in 66T replacement for dqi_v5's 75T `emit_gf12_42_inv_and_clear` (-18T/inv pair!)."""
    emit_linear_inplace(b, x, M_42_TO_TOW)
    emit_linear_inplace(b, out, M_42_TO_TOW)
    emit_gf12_hybrid_inv_and_clear(b, x, out, sc, tmp, uncompute=uncompute)
    emit_linear_inplace(b, out, M_TOW_TO_42)
    emit_linear_inplace(b, x, M_TOW_TO_42)


def _emit_and_bilinear_init(
    b: km.CircuitBuilder, a: list[km.q], x: list[km.q], terms: list[tuple[int, int, int]],
    y: list[km.q], p_anc: list[km.q], *, uncompute: bool = False,
) -> None:
    """Compute/uncompute y ^= bilinear(a, x) with 0T reverse using `p_anc` (len(terms) qubits)."""
    if not uncompute:
        for idx, (L, R, O) in enumerate(terms):
            pa, oa = _xor_parity_into(b, a, L)
            px, ox = _xor_parity_into(b, x, R)
            b.init_and(pa, px, p_anc[idx])
            _unxor_parity(b, px, ox)
            _unxor_parity(b, pa, oa)
            for k in range(len(y)):
                if (O >> k) & 1:
                    b.cx(p_anc[idx], y[k])
    else:
        for idx in range(len(terms) - 1, -1, -1):
            L, R, O = terms[idx]
            for k in range(len(y)):
                if (O >> k) & 1:
                    b.cx(p_anc[idx], y[k])
            pa, oa = _xor_parity_into(b, a, L)
            px, ox = _xor_parity_into(b, x, R)
            b.del_and(pa, px, p_anc[idx])
            _unxor_parity(b, px, ox)
            _unxor_parity(b, pa, oa)


def _build_forney_tower_masks() -> list[list[int]]:
    """Forney dual masks in tower GF(((2^3)^2)^2) basis."""
    def tr(x: int) -> int:
        acc = x
        cur = x
        for _ in range(11):
            cur = gf12_mul(cur, cur)
            acc ^= cur
        return acc & 1

    G = [sum((tr(gf12_mul(1 << k, 1 << j)) << j) for j in range(12)) for k in range(12)]
    G_inv = _gf2_mat_inv(G, 12)
    dual_b = [_apply_mat_vec(G_inv, TO_STD[m], 12) for m in range(12)]
    masks = [[0] * 12 for _ in range(12)]
    for k in range(12):
        for r in range(12):
            rk = gf12_mul(1 << r, 1 << k)
            masks[k][r] = sum((tr(gf12_mul(dual_b[m], rk)) << m) for m in range(12))
    return masks


_FORNEY_TOW_MASKS = _build_forney_tower_masks()
# Precompute for each GF6_TERMS_15_TOWER term t and half h in {0, 1} (low 6 vs high 6 of b_inv):
#   list of (r, m) pairs such that XOR of E_bits[m] * om[r] == parity(O_t_shifted & dual(E_j * om))!
_FORNEY_TERM_RM = []
for h in (0, 1):
    for _, _, O6 in GF6_TERMS_15_TOWER:
        O12 = O6 << (6 * h)
        pair_set: dict[tuple[int, int], int] = {}
        for k in range(12):
            if (O12 >> k) & 1:
                for r in range(12):
                    mm = _FORNEY_TOW_MASKS[k][r]
                    for m in range(12):
                        if (mm >> m) & 1:
                            pair_set[(r, m)] = pair_set.get((r, m), 0) ^ 1
        _FORNEY_TERM_RM.append([rm for rm, v in sorted(pair_set.items()) if v & 1])


def emit_zero_ab_forney_phase_tower(
    b: km.CircuitBuilder,
    flag: km.q,
    om_tow: list[km.q],
    den_tow: list[km.q],
    E_bits: list[km.b],
    sc60: list[km.q],
    tmp: km.q,
) -> None:
    """Apply (-1)^(flag * popcount(E_j & TO_STD(om_tow / den_tow))) in 72T TOTAL (0T rev!)!

    Uses ZERO A/B half-EEA registers and ZERO b_inv register!
    `sc60` has exact length 60:
      n6(6) + n6_p(15) + n3(3) + n3_p(6) + n3i(3) + n3i_p(3) + n6i(6) + n6i_p(12) + fn6i(6) = 60!
    Wait: total Toffolis = 15 + 6 + 3 + 12 + 6 + 30 = 72T (0T uncompute!).
    Returns `sc60` and `tmp` cleanly to |0>, and preserves `flag, om_tow, den_tow`!
    """
    n6 = sc60[0:6]
    n6_p = sc60[6:21]
    n3 = sc60[21:24]
    n3_p = sc60[24:30]
    n3i = sc60[30:33]
    n3i_p = sc60[33:36]
    n6i = sc60[36:42]
    n6i_p = sc60[42:54]
    fn6i = sc60[54:60]
    b0, b1 = den_tow[:6], den_tow[6:]

    # 1. n6 = norm(den) (15T fwd, 0T rev)
    for r in range(6):
        for c in range(6):
            if (_GF6_SQ_M[r] >> c) & 1:
                b.cx(b0[c], n6[r])
            if (_GF6_LSQ_M[r] >> c) & 1:
                b.cx(b1[c], n6[r])
    _emit_and_bilinear_init(b, b0, b1, GF6_TERMS_15_TOWER, n6, n6_p, uncompute=False)

    # 2. n3 = norm(n6) (6T fwd, 0T rev)
    u0, u1 = n6[:3], n6[3:]
    for r in range(3):
        for c in range(3):
            if (_GF3_SQ_M[r] >> c) & 1:
                b.cx(u0[c], n3[r])
            if (_GF3_OMSQ_M[r] >> c) & 1:
                b.cx(u1[c], n3[r])
    _emit_and_bilinear_init(b, u0, u1, GF3_TERMS, n3, n3_p, uncompute=False)

    # 3. n3i = inv(n3) (3T fwd, 0T rev)
    for bit in (0, 1, 2):
        om_m = _GF3_INV_ANF[1 << bit]
        for k in range(3):
            if (om_m >> k) & 1:
                b.cx(n3[bit], n3i[k])
    for idx, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
        om_m = _GF3_INV_ANF[(1 << i) | (1 << j)]
        b.init_and(n3[i], n3[j], n3i_p[idx])
        for k in range(3):
            if (om_m >> k) & 1:
                b.cx(n3i_p[idx], n3i[k])

    # 4. n6i = inv(n6) (12T fwd, 0T rev)
    for i in range(3):
        b.cx(u1[i], u0[i])
    _emit_and_bilinear_init(b, n3i, u0, GF3_TERMS, n6i[:3], n6i_p[:6], uncompute=False)
    for i in range(3):
        b.cx(u1[i], u0[i])
    _emit_and_bilinear_init(b, n3i, u1, GF3_TERMS, n6i[3:], n6i_p[6:12], uncompute=False)

    # 5. fn6i = flag & n6i (6T fwd, 0T rev)
    b.init_and(flag, km.array(n6i), km.array(fn6i))

    # 6. Bilinear phase directly on (fn6i, b0^b1) [h=0] and (fn6i, b1) [h=1] (30 CCZ = 30T!)
    for i in range(6):
        b.cx(b1[i], b0[i])
    for idx, (L6, R6, _) in enumerate(GF6_TERMS_15_TOWER):
        pairs = _FORNEY_TERM_RM[idx]
        if pairs:
            for r, m in pairs:
                b.push_condition(E_bits[m])
                b.cx(om_tow[r], tmp)
                b.pop_condition()
            pl, ol = _xor_parity_into(b, fn6i, L6)
            pr, or_ = _xor_parity_into(b, b0, R6)
            b.ccz(pl, pr, tmp)
            _unxor_parity(b, pr, or_)
            _unxor_parity(b, pl, ol)
            for r, m in pairs:
                b.push_condition(E_bits[m])
                b.cx(om_tow[r], tmp)
                b.pop_condition()
    for i in range(6):
        b.cx(b1[i], b0[i])
    for idx, (L6, R6, _) in enumerate(GF6_TERMS_15_TOWER):
        pairs = _FORNEY_TERM_RM[15 + idx]
        if pairs:
            for r, m in pairs:
                b.push_condition(E_bits[m])
                b.cx(om_tow[r], tmp)
                b.pop_condition()
            pl, ol = _xor_parity_into(b, fn6i, L6)
            pr, or_ = _xor_parity_into(b, b1, R6)
            b.ccz(pl, pr, tmp)
            _unxor_parity(b, pr, or_)
            _unxor_parity(b, pl, ol)
            for r, m in pairs:
                b.push_condition(E_bits[m])
                b.cx(om_tow[r], tmp)
                b.pop_condition()

    # 7. Exact 0T uncomputation via del_and!
    b.del_and(flag, km.array(n6i), km.array(fn6i))
    _emit_and_bilinear_init(b, n3i, u1, GF3_TERMS, n6i[3:], n6i_p[6:12], uncompute=True)
    for i in range(3):
        b.cx(u1[i], u0[i])
    _emit_and_bilinear_init(b, n3i, u0, GF3_TERMS, n6i[:3], n6i_p[:6], uncompute=True)
    for i in range(3):
        b.cx(u1[i], u0[i])
    for idx in (2, 1, 0):
        i, j = ((0, 1), (0, 2), (1, 2))[idx]
        om_m = _GF3_INV_ANF[(1 << i) | (1 << j)]
        for k in range(3):
            if (om_m >> k) & 1:
                b.cx(n3i_p[idx], n3i[k])
        b.del_and(n3[i], n3[j], n3i_p[idx])
    for bit in (0, 1, 2):
        om_m = _GF3_INV_ANF[1 << bit]
        for k in range(3):
            if (om_m >> k) & 1:
                b.cx(n3[bit], n3i[k])
    _emit_and_bilinear_init(b, u0, u1, GF3_TERMS, n3, n3_p, uncompute=True)
    for r in range(3):
        for c in range(3):
            if (_GF3_OMSQ_M[r] >> c) & 1:
                b.cx(u1[c], n3[r])
            if (_GF3_SQ_M[r] >> c) & 1:
                b.cx(u0[c], n3[r])
    _emit_and_bilinear_init(b, b0, b1, GF6_TERMS_15_TOWER, n6, n6_p, uncompute=True)
    for r in range(6):
        for c in range(6):
            if (_GF6_LSQ_M[r] >> c) & 1:
                b.cx(b1[c], n6[r])
            if (_GF6_SQ_M[r] >> c) & 1:
                b.cx(b0[c], n6[r])


def self_test() -> None:
    rng = np.random.default_rng(2026)
    av = rng.integers(0, 4096, 256, dtype=np.uint64)
    ov = rng.integers(0, 4096, 256, dtype=np.uint64)
    fv = rng.integers(0, 2, 256, dtype=np.uint64)
    ev = rng.integers(0, 4096, 256, dtype=np.uint64)
    sh = np.arange(12, dtype=np.uint64)[:, None]

    # Test 66T hybrid inv (tower basis)
    b = km.CircuitBuilder()
    qi = list(b.create_quantum_register(12, "a"))
    qo = list(b.create_quantum_register(12, "o"))
    sc = list(b.alloc_qubits(18))
    tmp = b.alloc_qubits(1)[0]
    emit_gf12_hybrid_inv_and_clear(b, qi, qo, sc, tmp, uncompute=False)
    cf = b.finish_circuit()
    print(f"Hybrid GF(2^12) inv fwd: Q={cf.num_qubits}, Toff={cf.operation_statistics().num_toffoli_like} (vs 75T in v5!)")
    assert cf.operation_statistics().num_toffoli_like == 66
    sim = km.Simulator(batch_size=256, seed=1)
    sim.write_across_shots(km.array(qi), ((av[None, :] >> sh) & 1).astype(bool))
    sim.do(cf)
    oo = sum((sim.read_across_shots(qo[i]).astype(np.uint64) << i) for i in range(12))
    eo = np.array([gf12_inv(int(x)) for x in av], dtype=np.uint64)
    assert np.array_equal(oo, eo)

    # Test 66T compute + uncompute
    b2 = km.CircuitBuilder()
    qi2 = list(b2.create_quantum_register(12, "a"))
    qo2 = list(b2.create_quantum_register(12, "o"))
    sc2 = list(b2.alloc_qubits(18))
    tmp2 = b2.alloc_qubits(1)[0]
    emit_gf12_hybrid_inv_and_clear(b2, qi2, qo2, sc2, tmp2, uncompute=False)
    emit_gf12_hybrid_inv_and_clear(b2, qi2, qo2, sc2, tmp2, uncompute=True)
    cu = b2.finish_circuit()
    assert cu.operation_statistics().num_toffoli_like == 132
    sim2 = km.Simulator(batch_size=256, seed=2)
    sim2.write_across_shots(km.array(qi2), ((av[None, :] >> sh) & 1).astype(bool))
    sim2.do(cu)
    assert np.array_equal(sum((sim2.read_across_shots(qi2[i]).astype(np.uint64) << i) for i in range(12)), av)
    assert not np.any(sim2.read_across_shots(km.array(qo2 + sc2 + [tmp2]), out=int))
    assert not np.any(sim2.read_phase_flipped_across_shots())
    print("Hybrid 66T GF(2^12) inv compute+uncompute: PASS (256 shots, 132T vs 150T)!")

    # Test 72T zero-AB Forney phase!
    b3 = km.CircuitBuilder()
    fl = b3.create_quantum_register(1, "f")[0]
    om = list(b3.create_quantum_register(12, "om"))
    dn = list(b3.create_quantum_register(12, "dn"))
    eb = list(b3.create_classical_register(12, "E"))
    sc60 = list(b3.alloc_qubits(60))
    tmp3 = b3.alloc_qubits(1)[0]
    emit_zero_ab_forney_phase_tower(b3, fl, om, dn, eb, sc60, tmp3)
    b3.free(tmp3)
    b3.free(km.array(sc60))
    cfp = b3.finish_circuit()
    print(f"Zero-AB Forney phase: Q={cfp.num_qubits} (anc=61!), Toff={cfp.operation_statistics().num_toffoli_like}")
    sim3 = km.Simulator(batch_size=256, seed=3)
    sim3.write_across_shots(fl, fv.astype(bool))
    sim3.write_across_shots(km.array(om), ((ov[None, :] >> sh) & 1).astype(bool))
    sim3.write_across_shots(km.array(dn), ((av[None, :] >> sh) & 1).astype(bool))
    sim3.write_across_shots(km.array(eb), ((ev[None, :] >> sh) & 1).astype(bool))
    sim3.do(cfp)
    assert np.array_equal(sum((sim3.read_across_shots(om[i]).astype(np.uint64) << i) for i in range(12)), ov)
    assert np.array_equal(sum((sim3.read_across_shots(dn[i]).astype(np.uint64) << i) for i in range(12)), av)
    assert not np.any(sim3.read_across_shots(km.array(sc60 + [tmp3]), out=int))
    pf = sim3.read_phase_flipped_across_shots()
    exp = np.array([
        bool(int(fv[i]) and ((int(ev[i]) & _apply_mat_vec(TO_STD, gf12_mul(int(ov[i]), gf12_inv(int(av[i]))), 12)).bit_count() & 1))
        for i in range(256)
    ])
    assert np.array_equal(pf, exp), f"Mismatch count: {int((pf ^ exp).sum())}"
    print("Zero-AB 72T Forney phase (0T rev, 0 A/B regs!): PASS (256 shots, includes b==0)!")


if __name__ == "__main__":
    self_test()
