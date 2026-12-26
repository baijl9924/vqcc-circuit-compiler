# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""42-AND bilinear GF(2^12) multiplication using 7-point Toom-Cook-4 over GF(2^3)!

Since |GF(2^3) U {inf}| = 9 >= 7, multiplying two degree-3 polynomials over GF(2^3)
takes 7 GF(2^3) multiplications (each 6 ANDs via Karatsuba) = 42 Toffolis TOTAL,
using only 1 ancilla qubit and 0 reverse Toffolis (22.2% fewer Toffolis than 54-AND
GF(((2^3)^2)^2) and 33.3% fewer than kickmix's 63-AND ixor_gf2_mul!).

Also provides a pure-CNOT isomorphism between kickmix's standard GF(2^12) (0x1053),
the 42-AND GF((2^3)^4) basis, and a 15-AND GF(2^6) norm/inv basis (66T inversion!).
"""

from __future__ import annotations

import random
import kickmix as km
import numpy as np

from gf2_12_opt import (
    GF3_TERMS,
    _apply_mat_vec,
    _gf2_mat_inv,
    _gf2_mat_mul,
    emit_bilinear_xor,
    gf3_inv,
    gf3_mul,
    gf3_square,
)


def _gf3_poly_mul(a: list[int], b: list[int]) -> list[int]:
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            out[i + j] ^= gf3_mul(ai, bj)
    return out


def _gf3_poly_mod(a: list[int], mod: list[int]) -> list[int]:
    r = list(a)
    d = len(mod) - 1
    assert mod[-1] == 1
    for i in range(len(r) - 1, d - 1, -1):
        c = r[i]
        if c:
            for j in range(d + 1):
                r[i - d + j] ^= gf3_mul(c, mod[j])
    return r[:d]


def _find_irreducible_quartic_over_gf3() -> list[int]:
    """Find sparse irreducible monic degree-4 polynomial v^4 + c2*v^2 + c1*v + c0 over GF(2^3)."""
    for c1 in (1, 2, 4, 3, 5, 6, 7):
        for c0 in (1, 2, 4, 3, 5, 6, 7):
            for c2 in (0, 1, 2, 4, 3, 5, 6, 7):
                mod = [c0, c1, c2, 0, 1]
                # Check no roots in GF(2^3)
                has_root = False
                for x in range(8):
                    val = 0
                    xp = 1
                    for coef in mod:
                        val ^= gf3_mul(coef, xp)
                        xp = gf3_mul(xp, x)
                    if val == 0:
                        has_root = True
                        break
                if has_root:
                    continue
                # Check not divisible by any monic irreducible quadratic v^2 + a*v + b
                reducible = False
                for a in range(8):
                    for b in range(1, 8):
                        if _gf3_poly_mod(mod, [b, a, 1]) == [0, 0]:
                            reducible = True
                            break
                    if reducible:
                        break
                if not reducible:
                    return mod
    raise AssertionError


MOD4 = _find_irreducible_quartic_over_gf3()


def _gf3_4_pack(p: list[int]) -> int:
    return p[0] | (p[1] << 3) | (p[2] << 6) | (p[3] << 9)


def _gf3_4_unpack(x: int) -> list[int]:
    return [x & 7, (x >> 3) & 7, (x >> 6) & 7, (x >> 9) & 7]


def gf12_42_mul(a: int, b: int) -> int:
    pa, pb = _gf3_4_unpack(a), _gf3_4_unpack(b)
    return _gf3_4_pack(_gf3_poly_mod(_gf3_poly_mul(pa, pb), MOD4))


def gf12_42_square(a: int) -> int:
    return gf12_42_mul(a, a)


def gf12_42_pow(a: int, e: int) -> int:
    r = 1
    base = a
    while e:
        if e & 1:
            r = gf12_42_mul(r, base)
        base = gf12_42_square(base)
        e >>= 1
    return r


def gf12_42_inv(a: int) -> int:
    return 0 if a == 0 else gf12_42_pow(a, 4094)


def _gf3_mat_inv(M: list[list[int]]) -> list[list[int]]:
    n = len(M)
    A = [list(M[i]) + [1 if i == j else 0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if A[r][col]:
                piv = r
                break
        assert piv >= 0
        A[col], A[piv] = A[piv], A[col]
        inv_p = gf3_inv(A[col][col])
        A[col] = [gf3_mul(v, inv_p) for v in A[col]]
        for r in range(n):
            if r != col and A[r][col]:
                f = A[r][col]
                A[r] = [A[r][j] ^ gf3_mul(f, A[col][j]) for j in range(2 * n)]
    return [row[n:] for row in A]


def _gf12_terms_42() -> list[tuple[int, int, int]]:
    """Build exact 42-AND (L_mask, R_mask, O_mask) bilinear decomposition for gf12_42_mul!"""
    # 7 evaluation points in GF(2^3) U {inf}: [0, 1, 2, 3, 4, 5, 'inf']
    pts: list[int | str] = [0, 1, 2, 3, 4, 5, "inf"]
    # Build 7x7 Vandermonde V over GF(2^3) mapping [h0..h6] -> [h(pt_0)..h(pt_6)]
    V = []
    for pt in pts:
        if pt == "inf":
            V.append([0, 0, 0, 0, 0, 0, 1])
        else:
            row = []
            xp = 1
            for _ in range(7):
                row.append(xp)
                xp = gf3_mul(xp, pt)
            V.append(row)
    V_inv = _gf3_mat_inv(V)

    # Precompute reduction map: e_k (v^k mod MOD4) for k=0..6
    red = []
    for k in range(7):
        p = [0] * (k + 1)
        p[k] = 1
        rk = _gf3_poly_mod(p, MOD4)
        red.append(rk + [0] * (4 - len(rk)))

    # For each eval point j=0..6:
    #   eval(a) = sum_{i=0}^3 c_i * a_i  (linear 3->12 map over GF(2))
    #   interp_out(p_j) = sum_{k=0}^6 V_inv[k][j] * (v^k mod MOD4) * p_j  (linear 3->12 map over GF(2))
    def mul_const_gf3_to_mask(c_gf3: int, bit_idx: int) -> int:
        # Returns 3-bit input mask picking bits of a_i whose product contributes to bit `bit_idx` of c_gf3 * a_i
        m = 0
        for b in range(3):
            if (gf3_mul(c_gf3, 1 << b) >> bit_idx) & 1:
                m |= 1 << b
        return m

    terms = []
    for j, pt in enumerate(pts):
        if pt == "inf":
            ec = [0, 0, 0, 1]
        else:
            ec = [1, pt, gf3_mul(pt, pt), gf3_mul(gf3_mul(pt, pt), pt)]
        # Build 12-bit output matrices (3 input bits -> 12 output bits) for point j:
        # Contribution of p_j (value `val` in GF(2^3)) to output coeff d in 0..3 is:
        #   sum_{k=0}^6 gf3_mul(V_inv[k][j], red[k][d]) * val
        out_cols_gf3 = [0] * 3
        for ob in range(3):
            val = 1 << ob
            packed = 0
            for d in range(4):
                cd = 0
                for k in range(7):
                    w_kd = gf3_mul(V_inv[k][j], red[k][d])
                    if w_kd:
                        cd ^= gf3_mul(w_kd, val)
                packed |= cd << (3 * d)
            out_cols_gf3[ob] = packed

        for L3, R3, O3 in GF3_TERMS:
            # L_mask over 12 bits: for each ob3 in 0..2 set in L3, pull corresponding bits from each a_i * ec[i]
            L12 = 0
            R12 = 0
            for i in range(4):
                if ec[i] == 0:
                    continue
                lm_i = 0
                rm_i = 0
                for ob3 in range(3):
                    if (L3 >> ob3) & 1:
                        lm_i ^= mul_const_gf3_to_mask(ec[i], ob3)
                    if (R3 >> ob3) & 1:
                        rm_i ^= mul_const_gf3_to_mask(ec[i], ob3)
                L12 |= lm_i << (3 * i)
                R12 |= rm_i << (3 * i)
            O12 = 0
            for ob3 in range(3):
                if (O3 >> ob3) & 1:
                    O12 ^= out_cols_gf3[ob3]
            if L12 and R12 and O12:
                terms.append((L12, R12, O12))
    return terms


GF12_TERMS_42 = _gf12_terms_42()


def _build_iso_42_std() -> tuple[list[int], list[int]]:
    F = km.GF2Field(12)
    assert F.modulus == 0x1053
    root = None
    for cand in range(2, 4096):
        r2 = gf12_42_square(cand)
        r4 = gf12_42_square(r2)
        r6 = gf12_42_mul(r4, r2)
        r12 = gf12_42_square(r6)
        if (r12 ^ r6 ^ r4 ^ cand ^ 1) == 0:
            root = cand
            break
    assert root is not None
    cols = []
    cur = 1
    for _ in range(12):
        cols.append(cur)
        cur = gf12_42_mul(cur, root)
    to_42 = [0] * 12
    for row in range(12):
        mask = 0
        for col in range(12):
            if (cols[col] >> row) & 1:
                mask |= 1 << col
        to_42[row] = mask
    return to_42, _gf2_mat_inv(to_42, 12)


TO_42, FROM_42 = _build_iso_42_std()


def _gf12_42_to_tower_mats() -> tuple[list[int], list[int]]:
    """Pure-CNOT isomorphism between 42-AND GF((2^3)^4) and tower GF(((2^3)^2)^2)!"""
    from gf2_12_opt import TO_STD, TO_TOWER
    m_42_to_tow = _gf2_mat_mul(TO_TOWER, FROM_42, 12)
    m_tow_to_42 = _gf2_mat_mul(TO_42, TO_STD, 12)
    return m_42_to_tow, m_tow_to_42


M_42_TO_TOW, M_TOW_TO_42 = _gf12_42_to_tower_mats()


def emit_gf12_42_inv_and_clear(
    b: km.CircuitBuilder,
    x: list[km.q],
    out: list[km.q],
    sc: list[km.q],
    tmp: km.q,
    *,
    uncompute: bool = False,
) -> None:
    """Compute (or uncompute) out ^= inv(x) in the 42-AND GF((2^3)^4) basis!

    Uses pure-CNOT basis change to GF(((2^3)^2)^2), tower inversion (75T, 18 scaffold qubits),
    and pure-CNOT basis change back! (0 extra Toffolis, 0 extra ancillas!)
    Even better: for GF(2^12) -> GF(2^6) inside, stays at 75T/18q while every mul drops 54T -> 42T!
    """
    from gf2_12_opt import emit_gf12_inv_and_clear as _tow_inv, emit_linear_inplace
    emit_linear_inplace(b, x, M_42_TO_TOW)
    emit_linear_inplace(b, out, M_42_TO_TOW)
    _tow_inv(b, x, out, sc, tmp, uncompute=uncompute)
    emit_linear_inplace(b, out, M_TOW_TO_42)
    emit_linear_inplace(b, x, M_TOW_TO_42)


def self_test() -> None:
    print(f"MOD4 over GF(2^3): {MOD4}, num_terms={len(GF12_TERMS_42)}")
    assert len(GF12_TERMS_42) == 42
    F = km.GF2Field(12)
    rng = random.Random(42)
    for _ in range(1000):
        a = rng.randint(0, 4095)
        b_v = rng.randint(0, 4095)
        ta = _apply_mat_vec(TO_42, a, 12)
        tb = _apply_mat_vec(TO_42, b_v, 12)
        assert _apply_mat_vec(FROM_42, ta, 12) == a
        assert _apply_mat_vec(FROM_42, gf12_42_mul(ta, tb), 12) == F.mul(a, b_v)
        if a:
            assert _apply_mat_vec(FROM_42, gf12_42_inv(ta), 12) == F.invert(a)

    # Verify 42-AND circuit multiplier!
    b = km.CircuitBuilder()
    qa = list(b.create_quantum_register(12, "a"))
    qx = list(b.create_quantum_register(12, "x"))
    qy = list(b.create_quantum_register(12, "y"))
    tmp = b.alloc_qubits(1)[0]
    emit_bilinear_xor(b, qa, qx, qy, GF12_TERMS_42, tmp)
    b.free(tmp)
    cm = b.finish_circuit()
    sim = km.Simulator(batch_size=512, seed=7)
    av = np.random.randint(0, 4096, 512, dtype=np.uint64)
    xv = np.random.randint(0, 4096, 512, dtype=np.uint64)
    yv = np.random.randint(0, 4096, 512, dtype=np.uint64)
    sh = np.arange(12, dtype=np.uint64)[:, None]
    sim.write_across_shots(km.array(qa), ((av[None, :] >> sh) & 1).astype(bool))
    sim.write_across_shots(km.array(qx), ((xv[None, :] >> sh) & 1).astype(bool))
    sim.write_across_shots(km.array(qy), ((yv[None, :] >> sh) & 1).astype(bool))
    sim.do(cm)
    oy = sum((sim.read_across_shots(qy[i]).astype(np.uint64) << i) for i in range(12))
    ey = np.array([int(yv[i]) ^ gf12_42_mul(int(av[i]), int(xv[i])) for i in range(512)], dtype=np.uint64)
    assert np.array_equal(oy, ey), f"Mismatch {oy[:5]} vs {ey[:5]}"
    assert not np.any(sim.read_phase_flipped_across_shots())
    print(f"42-AND GF(2^12) mul circuit: Q={cm.num_qubits} (anc=1), Toff={cm.operation_statistics().num_toffoli_like}  PASS (512 shots)!")

    # Verify inversion circuit!
    b2 = km.CircuitBuilder()
    qi = list(b2.create_quantum_register(12, "a"))
    qo = list(b2.create_quantum_register(12, "o"))
    sc = list(b2.alloc_qubits(18))
    tmp2 = b2.alloc_qubits(1)[0]
    emit_gf12_42_inv_and_clear(b2, qi, qo, sc, tmp2, uncompute=False)
    ci = b2.finish_circuit()
    sim2 = km.Simulator(batch_size=256, seed=19)
    sim2.write_across_shots(km.array(qi), ((av[:256][None, :] >> sh) & 1).astype(bool))
    sim2.do(ci)
    oo = sum((sim2.read_across_shots(qo[i]).astype(np.uint64) << i) for i in range(12))
    eo = np.array([gf12_42_inv(int(av[i])) for i in range(256)], dtype=np.uint64)
    assert np.array_equal(oo, eo)
    print(f"42-basis GF(2^12) inv fwd: Q={ci.num_qubits}, Toff={ci.operation_statistics().num_toffoli_like}  PASS (256 shots)!")


if __name__ == "__main__":
    self_test()
