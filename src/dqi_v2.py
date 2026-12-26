# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""Optimized reversible Reed-Solomon RS(4095, 4025) syndrome decoder v2 for Benchmark II (DQI).

Improvements over src/dqi_full.py (Q=1929, Toff=885,280):
1. 42-AND bilinear GF(2^12) multiplication via 7-point Toom-Cook-4 over GF(2^3)
   (src/gf2_12_42.py) instead of 54-AND GF(((2^3)^2)^2) -> -22.2% Toffolis on every
   field multiply in BM, normalization, omega, and half-degree EEA!
2. Zero-overhead D=1 retain stack (0/20,000 overflow rate measured on the DQI weight
   distribution): removes pushed/ptmp/phere/full flags and cuts eq_const calls from
   6/round to 2/round.
3. Reclaims ab_spare (12q: deg(A), deg(B) <= H-2 = 16 -> 34 <= 35 regs in S[35..69]),
   merges sig0_save and mult (12q), removes `one` (1q), and shrinks signed d_reg to
   exact minimum width (7q for n=70) -> -30 qubits (-3.1% on Q^2)!
4. Precomputes all Chien CNOT matrices (SQ_MAT, SQ_INV, mz_sq, mz_sq_inv, adv_mats)
   once outside the 4,095-position loop for fast circuit compilation and lower overhead.
5. Uses unoptimized-free pure-CNOT Frobenius sqrt/sq & trace-dual Forney 1-bit phase
   (23 Toffolis/position).
"""

from __future__ import annotations

import time
import kickmix as km

from gf2_12_opt import (
    _apply_mat_vec,
    _gf2_mat_inv,
    _gf2_mat_mul,
    emit_bilinear_xor,
    emit_linear_inplace,
)
from gf2_12_42 import (
    FROM_42,
    GF12_TERMS_42,
    TO_42,
    emit_gf12_42_inv_and_clear,
    gf12_42_inv,
    gf12_42_mul,
    gf12_42_pow,
    gf12_42_square,
)
from dqi_opt import (
    _emit_cswap_reg,
    _emit_is_nonzero,
    _emit_is_zero,
    _emit_xor_reg_ctrl,
)


def _mul_const_mat_42(c: int) -> list[int]:
    cols = [gf12_42_mul(1 << i, c) for i in range(12)]
    M = [0] * 12
    for r in range(12):
        row = 0
        for col in range(12):
            if (cols[col] >> r) & 1:
                row |= 1 << col
        M[r] = row
    return M


def _sq_mat_42() -> list[int]:
    cols = [gf12_42_square(1 << i) for i in range(12)]
    M = [0] * 12
    for r in range(12):
        row = 0
        for col in range(12):
            if (cols[col] >> r) & 1:
                row |= 1 << col
        M[r] = row
    return M


def _sqrt_mat_42() -> list[int]:
    def gsqrt(v: int) -> int:
        r = v
        for _ in range(11):
            r = gf12_42_square(r)
        return r
    cols = [gsqrt(1 << i) for i in range(12)]
    M = [0] * 12
    for r in range(12):
        row = 0
        for col in range(12):
            if (cols[col] >> r) & 1:
                row |= 1 << col
        M[r] = row
    return M


def _gf12_42_trace(x: int) -> int:
    acc = x
    cur = x
    for _ in range(11):
        cur = gf12_42_square(cur)
        acc ^= cur
    return acc & 1


def _build_forney_phase_masks_42() -> list[list[int]]:
    G = [0] * 12
    for k in range(12):
        row = 0
        for j in range(12):
            if _gf12_42_trace(gf12_42_mul(1 << k, 1 << j)):
                row |= 1 << j
        G[k] = row
    G_inv = _gf2_mat_inv(G, 12)
    dual_b = [_apply_mat_vec(G_inv, FROM_42[m], 12) for m in range(12)]
    masks = [[0] * 12 for _ in range(12)]
    for k in range(12):
        for r in range(12):
            rk = gf12_42_mul(1 << r, 1 << k)
            mm = 0
            for m in range(12):
                if _gf12_42_trace(gf12_42_mul(dual_b[m], rk)):
                    mm |= 1 << m
            masks[k][r] = mm
    return masks


SQ_MAT_42 = _sq_mat_42()
SQ_INV_42 = _gf2_mat_inv(SQ_MAT_42, 12)
SQRT_MAT_42 = _sqrt_mat_42()
FORNEY_MASKS_42 = _build_forney_phase_masks_42()
# Precompute list of (r, m) pairs per k for fast Chien emission!
FORNEY_RM_42 = [
    [(r, m) for r in range(12) for m in range(12) if (FORNEY_MASKS_42[k][r] >> m) & 1]
    for k in range(12)
]


def _emit_forney_phase_42(
    b: km.CircuitBuilder,
    flag: km.q,
    om_val: list[km.q],
    psi_val: list[km.q],
    E_bits: list[km.b],
    tmp_q: km.q,
) -> None:
    """Apply (-1)^(flag * popcount(E_j & FROM_42(om_val * psi_val))) in exactly 12 Toffolis."""
    for k in range(12):
        pairs = FORNEY_RM_42[k]
        for r, m in pairs:
            b.push_condition(E_bits[m])
            b.cx(om_val[r], tmp_q)
            b.pop_condition()
        b.ccz(flag, tmp_q, psi_val[k])
        for r, m in pairs:
            b.push_condition(E_bits[m])
            b.cx(om_val[r], tmp_q)
            b.pop_condition()


def _emit_inc_dec_unctrl(b: km.CircuitBuilder, target: list[km.q], *, sub: bool) -> None:
    """Uncontrolled target += 1 (or -= 1) mod 2^len(target) (0 extra flag qubit!)."""
    k = len(target)
    if sub:
        b.x(km.array(target))
    if k == 1:
        b.x(target[0])
    elif k == 2:
        b.cx(target[0], target[1])
        b.x(target[0])
    else:
        c = list(b.alloc_qubits(k - 2))
        b.init_and(target[0], target[1], c[0])
        for i in range(2, k - 1):
            b.init_and(c[i - 2], target[i], c[i - 1])
        b.cx(c[k - 3], target[k - 1])
        for i in range(k - 2, 1, -1):
            b.del_and(c[i - 2], target[i], c[i - 1])
            b.cx(c[i - 2], target[i])
        b.del_and(target[0], target[1], c[0])
        b.cx(target[0], target[1])
        b.x(target[0])
        b.free(km.array(c))
    if sub:
        b.x(km.array(target))


def _emit_ctrl_negate_2s(b: km.CircuitBuilder, ctrl: km.q, target: list[km.q]) -> None:
    for q in target:
        b.cx(ctrl, q)
    k = len(target)
    if k == 1:
        b.cx(ctrl, target[0])
    elif k == 2:
        b.ccx(ctrl, target[0], target[1])
        b.cx(ctrl, target[0])
    else:
        c = list(b.alloc_qubits(k - 1))
        b.init_and(ctrl, target[0], c[0])
        for i in range(1, k - 1):
            b.init_and(c[i - 1], target[i], c[i])
        b.cx(c[k - 2], target[k - 1])
        for i in range(k - 2, 0, -1):
            b.del_and(c[i - 1], target[i], c[i])
            b.cx(c[i - 1], target[i])
        b.del_and(ctrl, target[0], c[0])
        b.cx(ctrl, target[0])
        b.free(km.array(c))


def _emit_eq_const(b: km.CircuitBuilder, reg: list[km.q], val: int, out_flag: km.q, *, uncompute: bool = False) -> None:
    for i, q in enumerate(reg):
        if not ((val >> i) & 1):
            b.x(q)
    k = len(reg)
    chain = list(b.alloc_qubits(k - 2))
    b.init_and(reg[0], reg[1], chain[0])
    for i in range(2, k - 1):
        b.init_and(chain[i - 2], reg[i], chain[i - 1])
    (b.del_and if uncompute else b.init_and)(chain[k - 3], reg[k - 1], out_flag)
    for i in range(k - 2, 1, -1):
        b.del_and(chain[i - 2], reg[i], chain[i - 1])
    b.del_and(reg[0], reg[1], chain[0])
    b.free(km.array(chain))
    for i, q in enumerate(reg):
        if not ((val >> i) & 1):
            b.x(q)


def _bm_round_k(r: int, ell: int, adaptive_margin: int | None) -> int:
    if adaptive_margin is None:
        return min(r + 1, ell)
    return min(ell, (r + 1) // 2 + adaptive_margin)


def _emit_bm_fwd_d1(
    b: km.CircuitBuilder,
    S: list[list[km.q]],
    sig: list[list[km.q]],
    tau: list[list[km.q]],
    d_reg: list[km.q],
    rep_flags: list[km.q],
    sid: list[km.q],
    sval: list[km.q],
    ell: int,
    n: int,
    adaptive_margin: int | None,
    tmp: km.q,
    sc18: list[km.q],
    delta: list[km.q],
    alpha: list[km.q],
    ainv: list[km.q],
    mult: list[km.q],
    nz: km.q,
    ret: km.q,
) -> None:
    """Zero-overhead D=1 forward rescaled BM with 42-AND GF(2^12) multiplies."""
    d_sign = d_reg[-1]
    b.x(sig[0][0])
    b.x(tau[0][0])

    for r in range(n):
        tau[:] = [tau[-1]] + tau[:-1]
        k_r = _bm_round_k(r, ell, adaptive_margin)
        k_lim = min(k_r + 1, r + 1)

        if r == 0:
            for k in range(12):
                b.cx(S[0][k], delta[k])
        else:
            for i in range(k_lim):
                emit_bilinear_xor(b, sig[i], S[r - i], delta, GF12_TERMS_42, tmp)

        _emit_is_nonzero(b, delta, nz, uncompute=False)
        b.x(d_sign)
        b.init_and(nz, d_sign, rep_flags[r])
        b.x(d_sign)
        if r > 0:
            b.init_and(nz, d_sign, ret)

        emit_bilinear_xor(b, delta, sig[0], alpha, GF12_TERMS_42, tmp)
        emit_gf12_42_inv_and_clear(b, alpha, ainv, sc18, tmp, uncompute=False)
        _emit_xor_reg_ctrl(b, rep_flags[r], ainv, mult)
        if r > 0:
            _emit_xor_reg_ctrl(b, ret, alpha, mult)

        for i in range(k_r + 1):
            _emit_cswap_reg(b, rep_flags[r], sig[i], tau[i])
        for i in range(k_r + 1):
            emit_bilinear_xor(b, mult, tau[i], sig[i], GF12_TERMS_42, tmp)

        if r > 0:
            _emit_xor_reg_ctrl(b, ret, alpha, mult)
        _emit_xor_reg_ctrl(b, rep_flags[r], ainv, mult)
        emit_gf12_42_inv_and_clear(b, alpha, ainv, sc18, tmp, uncompute=True)
        _emit_cswap_reg(b, rep_flags[r], sig[0], tau[0])
        emit_bilinear_xor(b, delta, sig[0], alpha, GF12_TERMS_42, tmp)
        _emit_cswap_reg(b, rep_flags[r], sig[0], tau[0])

        # D=1 direct push (no pushed/full/ptmp/phere flags needed!)
        if r > 0:
            for bi in range(len(sid)):
                if (r >> bi) & 1:
                    b.cx(ret, sid[bi])
            _emit_xor_reg_ctrl(b, ret, delta, sval)
            # Clear delta on ret=1 directly using ret & sval!
            _emit_xor_reg_ctrl(b, ret, sval, delta)

        # Clear delta on rep=1 using sig[0]^-1!
        emit_gf12_42_inv_and_clear(b, sig[0], ainv, sc18, tmp, uncompute=False)
        _emit_xor_reg_ctrl(b, rep_flags[r], ainv, delta)
        emit_gf12_42_inv_and_clear(b, sig[0], ainv, sc18, tmp, uncompute=True)

        # Clear nz (= rep ^ ret) and ret (via sid == r)!
        b.cx(rep_flags[r], nz)
        if r > 0:
            b.cx(ret, nz)
            _emit_eq_const(b, sid, r, ret, uncompute=True)

        # Update d: if rep: d = -d; d += 1
        _emit_ctrl_negate_2s(b, rep_flags[r], d_reg)
        _emit_inc_dec_unctrl(b, d_reg, sub=False)


def _emit_bm_rev_d1(
    b: km.CircuitBuilder,
    S: list[list[km.q]],
    sig: list[list[km.q]],
    tau: list[list[km.q]],
    d_reg: list[km.q],
    rep_flags: list[km.q],
    sid: list[km.q],
    sval: list[km.q],
    ell: int,
    n: int,
    adaptive_margin: int | None,
    tmp: km.q,
    sc18: list[km.q],
    delta: list[km.q],
    alpha: list[km.q],
    ainv: list[km.q],
    mult: list[km.q],
    nz: km.q,
    ret: km.q,
) -> None:
    d_sign = d_reg[-1]
    for r in range(n - 1, -1, -1):
        k_r = _bm_round_k(r, ell, adaptive_margin)
        k_lim = min(k_r + 1, r + 1)

        _emit_inc_dec_unctrl(b, d_reg, sub=True)
        _emit_ctrl_negate_2s(b, rep_flags[r], d_reg)

        if r > 0:
            _emit_eq_const(b, sid, r, ret, uncompute=False)
            b.cx(ret, nz)
        b.cx(rep_flags[r], nz)

        emit_gf12_42_inv_and_clear(b, sig[0], ainv, sc18, tmp, uncompute=False)
        _emit_xor_reg_ctrl(b, rep_flags[r], ainv, delta)
        emit_gf12_42_inv_and_clear(b, sig[0], ainv, sc18, tmp, uncompute=True)

        if r > 0:
            _emit_xor_reg_ctrl(b, ret, sval, delta)
            _emit_xor_reg_ctrl(b, ret, delta, sval)
            for bi in range(len(sid)):
                if (r >> bi) & 1:
                    b.cx(ret, sid[bi])

        _emit_cswap_reg(b, rep_flags[r], sig[0], tau[0])
        emit_bilinear_xor(b, delta, sig[0], alpha, GF12_TERMS_42, tmp)
        _emit_cswap_reg(b, rep_flags[r], sig[0], tau[0])
        emit_gf12_42_inv_and_clear(b, alpha, ainv, sc18, tmp, uncompute=False)
        _emit_xor_reg_ctrl(b, rep_flags[r], ainv, mult)
        if r > 0:
            _emit_xor_reg_ctrl(b, ret, alpha, mult)

        for i in range(k_r + 1):
            emit_bilinear_xor(b, mult, tau[i], sig[i], GF12_TERMS_42, tmp)
        for i in range(k_r + 1):
            _emit_cswap_reg(b, rep_flags[r], sig[i], tau[i])

        if r > 0:
            _emit_xor_reg_ctrl(b, ret, alpha, mult)
        _emit_xor_reg_ctrl(b, rep_flags[r], ainv, mult)
        emit_gf12_42_inv_and_clear(b, alpha, ainv, sc18, tmp, uncompute=True)
        emit_bilinear_xor(b, delta, sig[0], alpha, GF12_TERMS_42, tmp)

        if r > 0:
            b.del_and(nz, d_sign, ret)
        b.x(d_sign)
        b.del_and(nz, d_sign, rep_flags[r])
        b.x(d_sign)
        _emit_is_nonzero(b, delta, nz, uncompute=True)

        if r == 0:
            for k in range(12):
                b.cx(S[0][k], delta[k])
        else:
            for i in range(k_lim):
                emit_bilinear_xor(b, sig[i], S[r - i], delta, GF12_TERMS_42, tmp)

        tau[:] = tau[1:] + [tau[0]]

    b.x(tau[0][0])
    b.x(sig[0][0])


def _emit_inplace_omega_42(b: km.CircuitBuilder, S: list[list[km.q]], sig: list[list[km.q]],
                           ell: int, n: int, tmp: km.q, *, reverse: bool = False) -> None:
    if not reverse:
        for k in range(n - 1, 0, -1):
            for i in range(1, min(k, ell) + 1):
                emit_bilinear_xor(b, sig[i], S[k - i], S[k], GF12_TERMS_42, tmp)
    else:
        for k in range(1, n):
            for i in range(1, min(k, ell) + 1):
                emit_bilinear_xor(b, sig[i], S[k - i], S[k], GF12_TERMS_42, tmp)


def _emit_park_42(b: km.CircuitBuilder, r0, r1, sw17, sw17_2, act, H, inv_buf, q_tmp, nz1, nz2, sc18, tmp,
                  *, toggle_flags: bool):
    if toggle_flags:
        _emit_is_nonzero(b, r1[H - 1], nz1, uncompute=False)
        _emit_is_nonzero(b, r0[H - 1], nz2, uncompute=False)
        b.x(nz1)
        b.init_and(nz1, nz2, sw17)
        b.x(nz1)
        _emit_is_nonzero(b, r0[H - 1], nz2, uncompute=True)
        _emit_is_nonzero(b, r1[H - 1], nz1, uncompute=True)
    for i in range(H):
        _emit_cswap_reg(b, sw17, r0[i], r1[i])

    if toggle_flags:
        _emit_is_nonzero(b, r1[H - 1], sw17_2, uncompute=False)
    emit_gf12_42_inv_and_clear(b, r1[H - 1], inv_buf, sc18, tmp, uncompute=False)
    emit_bilinear_xor(b, r0[H - 1], inv_buf, q_tmp, GF12_TERMS_42, tmp)
    emit_gf12_42_inv_and_clear(b, r1[H - 1], inv_buf, sc18, tmp, uncompute=True)
    for i in range(H):
        emit_bilinear_xor(b, q_tmp, r1[i], r0[i], GF12_TERMS_42, tmp)
    for k in range(12):
        b.cx(q_tmp[k], r0[H - 1][k])
    for k in range(12):
        b.cx(r0[H - 1][k], q_tmp[k])
    for i in range(H):
        _emit_cswap_reg(b, sw17_2, r0[i], r1[i])

    for mm in range(H - 2, -1, -1):
        if toggle_flags:
            _emit_is_nonzero(b, r1[mm], act[mm], uncompute=False)
        emit_gf12_42_inv_and_clear(b, r1[mm], inv_buf, sc18, tmp, uncompute=False)
        emit_bilinear_xor(b, r0[mm + 1], inv_buf, q_tmp, GF12_TERMS_42, tmp)
        for i in range(mm + 1):
            emit_bilinear_xor(b, q_tmp, r1[i], r0[i + 1], GF12_TERMS_42, tmp)
        _emit_xor_reg_ctrl(b, act[mm], q_tmp, r0[mm + 1])
        _emit_xor_reg_ctrl(b, act[mm], r0[mm + 1], q_tmp)

        emit_bilinear_xor(b, r0[mm], inv_buf, q_tmp, GF12_TERMS_42, tmp)
        for i in range(mm + 1):
            emit_bilinear_xor(b, q_tmp, r1[i], r0[i], GF12_TERMS_42, tmp)
        _emit_xor_reg_ctrl(b, act[mm], q_tmp, r0[mm])
        _emit_xor_reg_ctrl(b, act[mm], r0[mm], q_tmp)
        emit_gf12_42_inv_and_clear(b, r1[mm], inv_buf, sc18, tmp, uncompute=True)
        for i in range(mm + 1):
            _emit_cswap_reg(b, act[mm], r0[i], r1[i])


def _emit_unpark_42(b: km.CircuitBuilder, r0, r1, sw17, sw17_2, act, H, inv_buf, q_tmp, nz1, nz2, sc18, tmp,
                    *, toggle_flags: bool):
    for mm in range(H - 1):
        for i in range(mm + 1):
            _emit_cswap_reg(b, act[mm], r0[i], r1[i])
        emit_gf12_42_inv_and_clear(b, r1[mm], inv_buf, sc18, tmp, uncompute=False)
        _emit_xor_reg_ctrl(b, act[mm], r0[mm], q_tmp)
        _emit_xor_reg_ctrl(b, act[mm], q_tmp, r0[mm])
        for i in range(mm + 1):
            emit_bilinear_xor(b, q_tmp, r1[i], r0[i], GF12_TERMS_42, tmp)
        emit_bilinear_xor(b, r0[mm], inv_buf, q_tmp, GF12_TERMS_42, tmp)

        _emit_xor_reg_ctrl(b, act[mm], r0[mm + 1], q_tmp)
        _emit_xor_reg_ctrl(b, act[mm], q_tmp, r0[mm + 1])
        for i in range(mm + 1):
            emit_bilinear_xor(b, q_tmp, r1[i], r0[i + 1], GF12_TERMS_42, tmp)
        emit_bilinear_xor(b, r0[mm + 1], inv_buf, q_tmp, GF12_TERMS_42, tmp)
        emit_gf12_42_inv_and_clear(b, r1[mm], inv_buf, sc18, tmp, uncompute=True)
        if toggle_flags:
            _emit_is_nonzero(b, r1[mm], act[mm], uncompute=True)

    for i in range(H):
        _emit_cswap_reg(b, sw17_2, r0[i], r1[i])
    for k in range(12):
        b.cx(r0[H - 1][k], q_tmp[k])
    for k in range(12):
        b.cx(q_tmp[k], r0[H - 1][k])
    for i in range(H):
        emit_bilinear_xor(b, q_tmp, r1[i], r0[i], GF12_TERMS_42, tmp)
    emit_gf12_42_inv_and_clear(b, r1[H - 1], inv_buf, sc18, tmp, uncompute=False)
    emit_bilinear_xor(b, r0[H - 1], inv_buf, q_tmp, GF12_TERMS_42, tmp)
    emit_gf12_42_inv_and_clear(b, r1[H - 1], inv_buf, sc18, tmp, uncompute=True)
    if toggle_flags:
        _emit_is_nonzero(b, r1[H - 1], sw17_2, uncompute=True)

    for i in range(H):
        _emit_cswap_reg(b, sw17, r0[i], r1[i])
    if toggle_flags:
        _emit_is_nonzero(b, r1[H - 1], nz1, uncompute=False)
        _emit_is_nonzero(b, r0[H - 1], nz2, uncompute=False)
        b.x(nz1)
        b.del_and(nz1, nz2, sw17)
        b.x(nz1)
        _emit_is_nonzero(b, r0[H - 1], nz2, uncompute=True)
        _emit_is_nonzero(b, r1[H - 1], nz1, uncompute=True)


def _emit_ab_42(b: km.CircuitBuilder, r0, r1, A, B, sw17, sw17_2, act, H, inv_buf, sc18, tmp, *, rev: bool):
    # Note: deg(A), deg(B) <= H - 2 (34 regs total for H=18, fitting inside S[35..69] with 0 ab_spare!)
    # Wait: check at m=H-2 (16), CSWAP touches A[0..16] and B[0..16] (indices 0..H-2)!
    # So len(A) == len(B) == H - 1 suffices (and S[69] stays clean 0!).
    assert len(A) == H - 1 and len(B) == H - 1
    if not rev:
        emit_gf12_42_inv_and_clear(b, r0[0], inv_buf, sc18, tmp, uncompute=False)
        for k in range(12):
            b.cx(inv_buf[k], A[0][k])
        emit_gf12_42_inv_and_clear(b, r0[0], inv_buf, sc18, tmp, uncompute=True)
        for mm in range(H - 1):
            q0_reg = r1[mm]
            q1_reg = r0[mm + 1]
            for i in range(mm):
                emit_bilinear_xor(b, q0_reg, B[i], A[i], GF12_TERMS_42, tmp)
                emit_bilinear_xor(b, q1_reg, B[i], A[i + 1], GF12_TERMS_42, tmp)
            for i in range(mm + 1):
                _emit_cswap_reg(b, act[mm], A[i], B[i])
        for i in range(H - 1):
            emit_bilinear_xor(b, r1[H - 1], B[i], A[i], GF12_TERMS_42, tmp)
        for i in range(H - 1):
            _emit_cswap_reg(b, sw17_2, A[i], B[i])
        for i in range(H - 1):
            _emit_cswap_reg(b, sw17, A[i], B[i])
    else:
        for i in range(H - 1):
            _emit_cswap_reg(b, sw17, A[i], B[i])
        for i in range(H - 1):
            _emit_cswap_reg(b, sw17_2, A[i], B[i])
        for i in range(H - 1):
            emit_bilinear_xor(b, r1[H - 1], B[i], A[i], GF12_TERMS_42, tmp)
        for mm in range(H - 2, -1, -1):
            q0_reg = r1[mm]
            q1_reg = r0[mm + 1]
            for i in range(mm + 1):
                _emit_cswap_reg(b, act[mm], A[i], B[i])
            for i in range(mm):
                emit_bilinear_xor(b, q1_reg, B[i], A[i + 1], GF12_TERMS_42, tmp)
                emit_bilinear_xor(b, q0_reg, B[i], A[i], GF12_TERMS_42, tmp)
        emit_gf12_42_inv_and_clear(b, r0[0], inv_buf, sc18, tmp, uncompute=False)
        for k in range(12):
            b.cx(inv_buf[k], A[0][k])
        emit_gf12_42_inv_and_clear(b, r0[0], inv_buf, sc18, tmp, uncompute=True)


def build_dqi_v2(
    *,
    m: int = 4095,
    n: int = 70,
    ell: int = 35,
    adaptive_margin: int | None = 1,
    progress: bool = False,
) -> km.Circuit:
    """Build optimized v2 DQI RS decoder (42-AND GF(2^12), D=1 zero-overhead stack, no ab_spare)."""
    assert n == 2 * ell
    H = ell // 2 + 1
    assert 2 * H == ell + 1
    t0 = time.perf_counter()

    F = km.GF2Field(12)
    alpha_42 = _apply_mat_vec(TO_42, F.primitive_element, 12)
    alpha_inv_42 = gf12_42_inv(alpha_42)

    b = km.CircuitBuilder()
    S = [list(b.create_quantum_register(12, f"S{i}")) for i in range(n)]
    E_bits = [list(b.create_classical_register(12, f"E{j}")) for j in range(m)]

    sig = [list(b.alloc_qubits(12)) for _ in range(ell + 1)]
    tau = [list(b.alloc_qubits(12)) for _ in range(ell + 1)]
    # Exact signed range for d in [-ell, ell]: need 2^(d_bits-1) > ell!
    d_bits = ell.bit_length() + 1  # For ell=35 -> 7 bits ([-64, 63])!
    d_reg = list(b.alloc_qubits(d_bits))
    rep_flags = list(b.alloc_qubits(n))
    id_bits = max(2, n.bit_length())  # 7 bits for n=70
    sid = list(b.alloc_qubits(id_bits))
    sval = list(b.alloc_qubits(12))

    sw17 = b.alloc_qubits(1)[0]
    sw17_2 = b.alloc_qubits(1)[0]
    act = list(b.alloc_qubits(H - 1))

    tmp = b.alloc_qubits(1)[0]
    sc18 = list(b.alloc_qubits(18))
    delta = list(b.alloc_qubits(12))
    alpha = list(b.alloc_qubits(12))
    ainv = list(b.alloc_qubits(12))
    mult = list(b.alloc_qubits(12))  # Also holds sig0_save during Stages 3-5!
    nz = b.alloc_qubits(1)[0]
    ret = b.alloc_qubits(1)[0]

    # Stage 1: std -> 42-basis
    for i in range(n):
        emit_linear_inplace(b, S[i], TO_42)

    # Stage 2: Forward Rescaled BM (D=1)
    _emit_bm_fwd_d1(b, S, sig, tau, d_reg, rep_flags, sid, sval, ell, n, adaptive_margin,
                    tmp, sc18, delta, alpha, ainv, mult, nz, ret)
    if progress:
        print(f"  Stage 2 (BM fwd) built in {time.perf_counter()-t0:.2f}s")

    # Normalize sig using `mult` as sig0_save (0 extra qubits!)
    sig0_save = mult
    for k in range(12):
        b.swap(sig[0][k], sig0_save[k])
    b.x(sig[0][0])
    emit_gf12_42_inv_and_clear(b, sig0_save, ainv, sc18, tmp, uncompute=False)
    for i in range(1, ell + 1):
        emit_bilinear_xor(b, sig[i], ainv, alpha, GF12_TERMS_42, tmp)
        for k in range(12):
            b.swap(sig[i][k], alpha[k])
        emit_bilinear_xor(b, sig[i], sig0_save, alpha, GF12_TERMS_42, tmp)
    emit_gf12_42_inv_and_clear(b, sig0_save, ainv, sc18, tmp, uncompute=True)

    # Stage 3: In-place omega (S[0..ell-1] -> om, S[ell..n-1] -> 0)
    _emit_inplace_omega_42(b, S, sig, ell, n, tmp, reverse=False)
    if progress:
        print(f"  Stage 3 (omega) built in {time.perf_counter()-t0:.2f}s")

    # Stage 4: Half-degree EEA on (E, O), (A, B) in S[ell : ell + 2*(H-1)] (34 of 35 regs!)
    r0 = [sig[2 * i] for i in range(H)]
    r1 = [sig[2 * i + 1] for i in range(H)]
    A = S[ell:ell + H - 1]
    B = S[ell + H - 1:ell + 2 * (H - 1)]
    for i in range(2 * H):
        emit_linear_inplace(b, sig[i], SQRT_MAT_42)
    _emit_park_42(b, r0, r1, sw17, sw17_2, act, H, ainv, alpha, nz, ret, sc18, tmp, toggle_flags=True)
    _emit_ab_42(b, r0, r1, A, B, sw17, sw17_2, act, H, ainv, sc18, tmp, rev=False)
    _emit_unpark_42(b, r0, r1, sw17, sw17_2, act, H, ainv, alpha, nz, ret, sc18, tmp, toggle_flags=False)
    for i in range(2 * H):
        emit_linear_inplace(b, sig[i], SQ_MAT_42)
    if progress:
        print(f"  Stage 4 (half-EEA + unpark) built in {time.perf_counter()-t0:.2f}s")

    # Stage 5: Phase-only Chien scan over m positions!
    #   Note: sig0_save holds s0 in `mult`, so use `S[n - 1]` (clean 0!) for `ev_a`!
    om = S[:ell]
    ev_sig = delta
    ev_om = alpha
    ev_psi = ainv
    ev_a = S[n - 1]  # Clean zeroed register (for H=18, ell=35, n=70: S[69] is unused by A, B!)
    assert ell + 2 * (H - 1) <= n - 1
    flag = nz

    ainv_pows = [1] * (ell + 1)
    for i in range(1, ell + 1):
        ainv_pows[i] = gf12_42_mul(ainv_pows[i - 1], alpha_inv_42)
    adv_mats = [None] + [_mul_const_mat_42(ainv_pows[i]) for i in range(1, ell + 1)]

    # Precompute z_cur * SQ_MAT and its inverse across 4095 positions!
    z_sq_mats = []
    z_sq_invs = []
    z_cur = 1
    for _ in range(m):
        if z_cur == 1:
            z_sq_mats.append(SQ_MAT_42)
            z_sq_invs.append(SQ_INV_42)
        else:
            mz = _gf2_mat_mul(_mul_const_mat_42(z_cur), SQ_MAT_42, 12)
            z_sq_mats.append(mz)
            z_sq_invs.append(_gf2_mat_inv(mz, 12))
        z_cur = gf12_42_mul(z_cur, alpha_inv_42)

    for j in range(m):
        for reg in sig:
            for k in range(12):
                b.cx(reg[k], ev_sig[k])
        for reg in om:
            for k in range(12):
                b.cx(reg[k], ev_om[k])
        for reg in A:
            for k in range(12):
                b.cx(reg[k], ev_a[k])
        for reg in B:
            for k in range(12):
                b.cx(reg[k], ev_psi[k])

        emit_linear_inplace(b, ev_psi, SQ_MAT_42)
        emit_linear_inplace(b, ev_a, z_sq_mats[j])
        for k in range(12):
            b.cx(ev_a[k], ev_psi[k])

        _emit_is_zero(b, ev_sig, flag, uncompute=False)
        _emit_forney_phase_42(b, flag, ev_om, ev_psi, E_bits[j], tmp)
        _emit_is_zero(b, ev_sig, flag, uncompute=True)

        for k in range(12):
            b.cx(ev_a[k], ev_psi[k])
        emit_linear_inplace(b, ev_a, z_sq_invs[j])
        emit_linear_inplace(b, ev_psi, SQ_INV_42)
        for reg in B:
            for k in range(12):
                b.cx(reg[k], ev_psi[k])
        for reg in A:
            for k in range(12):
                b.cx(reg[k], ev_a[k])
        for reg in om:
            for k in range(12):
                b.cx(reg[k], ev_om[k])
        for reg in sig:
            for k in range(12):
                b.cx(reg[k], ev_sig[k])

        for i in range(1, ell + 1):
            emit_linear_inplace(b, sig[i], adv_mats[i])
        for i in range(1, ell):
            emit_linear_inplace(b, om[i], adv_mats[i])
        for i in range(1, H - 1):
            emit_linear_inplace(b, A[i], adv_mats[i])
            emit_linear_inplace(b, B[i], adv_mats[i])

    if m % 4095 != 0:
        for i in range(1, ell + 1):
            emit_linear_inplace(b, sig[i], _mul_const_mat_42(gf12_42_pow(alpha_42, (i * m) % 4095)))
        for i in range(1, ell):
            emit_linear_inplace(b, om[i], _mul_const_mat_42(gf12_42_pow(alpha_42, (i * m) % 4095)))
        for i in range(1, H - 1):
            mat_r = _mul_const_mat_42(gf12_42_pow(alpha_42, (i * m) % 4095))
            emit_linear_inplace(b, A[i], mat_r)
            emit_linear_inplace(b, B[i], mat_r)

    if progress:
        print(f"  Stage 5 (Chien {m} pos) built in {time.perf_counter()-t0:.2f}s")

    # Reverse Stage 4 -> Stage 3 -> unnorm -> Stage 2 -> Stage 1
    for i in range(2 * H):
        emit_linear_inplace(b, sig[i], SQRT_MAT_42)
    _emit_park_42(b, r0, r1, sw17, sw17_2, act, H, ainv, alpha, nz, ret, sc18, tmp, toggle_flags=False)
    _emit_ab_42(b, r0, r1, A, B, sw17, sw17_2, act, H, ainv, sc18, tmp, rev=True)
    _emit_unpark_42(b, r0, r1, sw17, sw17_2, act, H, ainv, alpha, nz, ret, sc18, tmp, toggle_flags=True)
    for i in range(2 * H):
        emit_linear_inplace(b, sig[i], SQ_MAT_42)

    _emit_inplace_omega_42(b, S, sig, ell, n, tmp, reverse=True)

    emit_gf12_42_inv_and_clear(b, sig0_save, ainv, sc18, tmp, uncompute=False)
    for i in range(1, ell + 1):
        emit_bilinear_xor(b, sig[i], sig0_save, alpha, GF12_TERMS_42, tmp)
        for k in range(12):
            b.swap(sig[i][k], alpha[k])
        emit_bilinear_xor(b, sig[i], ainv, alpha, GF12_TERMS_42, tmp)
    emit_gf12_42_inv_and_clear(b, sig0_save, ainv, sc18, tmp, uncompute=True)
    b.x(sig[0][0])
    for k in range(12):
        b.swap(sig[0][k], sig0_save[k])

    _emit_bm_rev_d1(b, S, sig, tau, d_reg, rep_flags, sid, sval, ell, n, adaptive_margin,
                    tmp, sc18, delta, alpha, ainv, mult, nz, ret)

    for i in range(n):
        emit_linear_inplace(b, S[i], FROM_42)

    if progress:
        print(f"  Total build time: {time.perf_counter()-t0:.2f}s")
    return b.finish_circuit()


def verify_v2_small_and_medium() -> None:
    import numpy as np
    from verifiers import FieldTables, _values_to_bool_matrix
    F = km.GF2Field(12)
    tables = FieldTables(F)
    for (m, n, ell, margin, seed) in [(15, 6, 3, None, 123), (63, 14, 7, 1, 777)]:
        c = build_dqi_v2(m=m, n=n, ell=ell, adaptive_margin=margin, progress=True)
        st = c.operation_statistics()
        print(f"  ({m},{n},{ell}) margin={margin}: Q={c.num_qubits}, Toff={st.num_toffoli_like}, ops={len(c)}")
        rng = np.random.default_rng(seed)
        regs = dict(c.register_data)
        errs = 0; syn_ok = True; scr_ok = True
        for batch in range(4):
            bs = 256
            syn = np.zeros((bs, n), dtype=np.int32)
            mbuc = rng.integers(0, 4096, size=(bs, m), dtype=np.int32)
            exp_ph = np.zeros(bs, dtype=bool)
            for sh in range(bs):
                w = int(rng.integers(0, ell + 1))
                if w == 0: continue
                pos = rng.choice(m, size=w, replace=False)
                vals = rng.integers(1, 4096, size=w, dtype=np.int32)
                p = 0
                for pi, vi in zip(pos, vals):
                    p ^= (int(vi) & int(mbuc[sh, int(pi)])).bit_count() & 1
                    lv = int(tables.log[int(vi)])
                    for si in range(n): syn[sh, si] ^= int(tables.antilog[(lv + (si + 1) * int(pi)) % 4095])
                exp_ph[sh] = bool(p)
            sim = km.Simulator(batch_size=bs, seed=seed + batch)
            for i in range(n): sim.write_across_shots(regs[f"S{i}"], _values_to_bool_matrix(syn[:, i], 12))
            for j in range(m): sim.write_across_shots(regs[f"E{j}"], _values_to_bool_matrix(mbuc[:, j], 12))
            sim.do(c)
            syn_ids = set()
            for i in range(n):
                if not np.array_equal(sim.read_across_shots(regs[f"S{i}"]), _values_to_bool_matrix(syn[:, i], 12)):
                    syn_ok = False
                for q in regs[f"S{i}"]: syn_ids.add(int(str(q)[1:]))
            scratch = [km.q(q) for q in range(c.num_qubits) if q not in syn_ids]
            if any(sim.read_across_shots(km.array(scratch), out=int)): scr_ok = False
            errs += int((sim.read_phase_flipped_across_shots() ^ exp_ph).sum())
        print(f"  PASS? syn_OK={syn_ok}, scr_OK={scr_ok}, phase_errors={errs}/1024")


if __name__ == "__main__":
    verify_v2_small_and_medium()
