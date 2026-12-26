# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""Optimized reversible Reed-Solomon RS(4095, 4025) syndrome decoder v7.

Key improvements over dqi_v6.py (Q=1,941, Toff=841,790, est_S(k=0)=3.7780e+12 / 6.47x):
  1. Truncated omega computation: computes ONLY om[0..ell-1] = S[0..ell-1] instead of
     S[0..n-1] (S[ell..n-1] is never read without half-EEA!). Saves 2,450 GF(2^12)
     multiplies (-102,900 Toffolis, -12.2% of total Toffolis!).
  2. Unnormalized sig[0]: Forney's ratio om(x)/sig'(x) is invariant to scaling sig(z)
     by any nonzero constant sig[0]. Scales S[0..ell-1] in-place by sig[0] using a
     temporary sig0_inv freed BEFORE Chien search -> eliminates sig0_save (12q) peak!
  3. Zero-register in-place Chien accumulators: XORs sig[1..ell] into sig[0] (for
     ev_sig), om[1..ell-1] into om[0] (for ev_om), and odd sig[3,5,...] into sig[1]
     (for ev_den), restoring via CNOTs after each gate -> eliminates ev_om(12) and
     ev_den(12) (-24q, 0T extra, zero .kmb bloat!).
  4. Optional reversible `rep_flags` compression (`compress_rep=True`): replaces
     rep_flags[0..n-1] (70q) with (z_ids[0..D_zero-1], z_full, gap_cnt) = 23q for
     D_zero=2 (-47q!). Uses exact strictly-increasing gap-run flushing: rep_r == 0
     increments gap_cnt; rep_r == 1 flushes gap_cnt (<= 2) into z_ids so rep_r clears
     via (gap_cnt == 0). Combined peak Q drops 1,941 -> ~1,858 (-83q vs v6, -96q vs v5!).
"""

from __future__ import annotations

import os
import time
import kickmix as km

from gf2_12_opt import (
    _apply_mat_vec,
    _gf2_mat_mul,
    emit_bilinear_xor,
    emit_linear_inplace,
)
from gf2_12_42 import (
    FROM_42,
    GF12_TERMS_42,
    M_42_TO_TOW,
    M_TOW_TO_42,
    TO_42,
    gf12_42_inv,
    gf12_42_mul,
    gf12_42_pow,
)
from gf2_12_hybrid import (
    emit_gf12_42_hybrid_inv_and_clear,
    emit_zero_ab_forney_phase_tower,
)
from dqi_opt import _emit_cswap_reg, _emit_is_nonzero, _emit_xor_reg_ctrl
from dqi_v2 import (
    _bm_round_k,
    _emit_ctrl_negate_2s,
    _emit_eq_const,
    _emit_inc_dec_unctrl,
    _mul_const_mat_42,
)
from dqi_v6 import (
    _emit_bm_fwd_d2_hybrid,
    _emit_bm_rev_d2_hybrid,
    _emit_is_zero_keep_tree,
)


def _emit_ctrl_inc_dec(b: km.CircuitBuilder, ctrl: km.q, target: list[km.q], *, sub: bool) -> None:
    """Controlled target += 1 (or -= 1) mod 2^len(target) using clean carry chain."""
    k = len(target)
    if sub:
        for q in target:
            b.cx(ctrl, q)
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
    if sub:
        for q in target:
            b.cx(ctrl, q)


def _emit_is_zero_tmp(b: km.CircuitBuilder, reg: list[km.q], out_flag: km.q, *, uncompute: bool = False) -> None:
    k = len(reg)
    b.x(km.array(reg))
    if k == 1:
        b.cx(reg[0], out_flag)
    elif k == 2:
        (b.del_and if uncompute else b.init_and)(reg[0], reg[1], out_flag)
    else:
        chain = list(b.alloc_qubits(k - 2))
        b.init_and(reg[0], reg[1], chain[0])
        for i in range(2, k - 1):
            b.init_and(chain[i - 2], reg[i], chain[i - 1])
        (b.del_and if uncompute else b.init_and)(chain[k - 3], reg[k - 1], out_flag)
        for i in range(k - 2, 1, -1):
            b.del_and(chain[i - 2], reg[i], chain[i - 1])
        b.del_and(reg[0], reg[1], chain[0])
        b.free(km.array(chain))
    b.x(km.array(reg))


def _emit_gap_match_post(
    b: km.CircuitBuilder,
    g: int,
    z_val: int,
    rep_r: km.q,
    gap_cnt: list[km.q],
    z_ids: list[list[km.q]],
    z_full: list[km.q],
    slot: int,
    out_flag: km.q,
    temps: list[km.q],
    *,
    uncompute: bool,
) -> None:
    """Toggle out_flag ^= rep_r & (gap_cnt==g-1) & z_full[slot] & (z_ids[slot]==z_val) & (last or ~z_full[slot+1])."""
    D = len(z_ids)
    has_next = slot + 1 < D
    t_eq, t_g, t1, t2, t3 = temps[:5]
    _emit_eq_const(b, z_ids[slot], z_val, t_eq, uncompute=False)
    _emit_eq_const(b, gap_cnt, g - 1, t_g, uncompute=False)
    b.init_and(t_eq, t_g, t1)
    b.init_and(t1, z_full[slot], t2)
    if has_next:
        b.x(z_full[slot + 1])
        b.init_and(t2, z_full[slot + 1], t3)
        (b.del_and if uncompute else b.init_and)(t3, rep_r, out_flag)
        b.del_and(t2, z_full[slot + 1], t3)
        b.x(z_full[slot + 1])
    else:
        (b.del_and if uncompute else b.init_and)(t2, rep_r, out_flag)
    b.del_and(t1, z_full[slot], t2)
    b.del_and(t_eq, t_g, t1)
    _emit_eq_const(b, gap_cnt, g - 1, t_g, uncompute=True)
    _emit_eq_const(b, z_ids[slot], z_val, t_eq, uncompute=True)


def _emit_gap_push_step_fwd(
    b: km.CircuitBuilder,
    g: int,
    z_val: int,
    rep_r: km.q,
    gap_cnt: list[km.q],
    z_ids: list[list[km.q]],
    z_full: list[km.q],
    slot: int,
    sflag: km.q,
    ptmp: km.q,
    phere: km.q,
    aux: km.q,
    temps: list[km.q],
) -> None:
    """Push z_val into z_ids[slot] iff rep_r & (gap_cnt==g) & ~z_full[slot] & (slot==0 or z_full[slot-1])."""
    _emit_eq_const(b, gap_cnt, g, sflag, uncompute=False)
    b.init_and(rep_r, sflag, ptmp)
    _emit_eq_const(b, gap_cnt, g, sflag, uncompute=True)
    b.x(z_full[slot])
    if slot == 0:
        b.init_and(ptmp, z_full[0], phere)
    else:
        b.init_and(ptmp, z_full[slot], aux)
        b.init_and(aux, z_full[slot - 1], phere)
        b.del_and(ptmp, z_full[slot], aux)
    b.x(z_full[slot])
    _emit_eq_const(b, gap_cnt, g, sflag, uncompute=False)
    b.del_and(rep_r, sflag, ptmp)
    _emit_eq_const(b, gap_cnt, g, sflag, uncompute=True)

    for bi in range(len(z_ids[slot])):
        if (z_val >> bi) & 1:
            b.cx(phere, z_ids[slot][bi])
    b.cx(phere, z_full[slot])
    diff = g ^ (g - 1)
    for bi in range(len(gap_cnt)):
        if (diff >> bi) & 1:
            b.cx(phere, gap_cnt[bi])

    _emit_gap_match_post(b, g, z_val, rep_r, gap_cnt, z_ids, z_full, slot, phere, temps, uncompute=True)


def _emit_gap_push_step_rev(
    b: km.CircuitBuilder,
    g: int,
    z_val: int,
    rep_r: km.q,
    gap_cnt: list[km.q],
    z_ids: list[list[km.q]],
    z_full: list[km.q],
    slot: int,
    sflag: km.q,
    ptmp: km.q,
    phere: km.q,
    aux: km.q,
    temps: list[km.q],
) -> None:
    """Exact inverse of `_emit_gap_push_step_fwd`."""
    _emit_gap_match_post(b, g, z_val, rep_r, gap_cnt, z_ids, z_full, slot, phere, temps, uncompute=False)

    diff = g ^ (g - 1)
    for bi in range(len(gap_cnt)):
        if (diff >> bi) & 1:
            b.cx(phere, gap_cnt[bi])
    b.cx(phere, z_full[slot])
    for bi in range(len(z_ids[slot])):
        if (z_val >> bi) & 1:
            b.cx(phere, z_ids[slot][bi])

    _emit_eq_const(b, gap_cnt, g, sflag, uncompute=False)
    b.init_and(rep_r, sflag, ptmp)
    _emit_eq_const(b, gap_cnt, g, sflag, uncompute=True)
    b.x(z_full[slot])
    if slot == 0:
        b.del_and(ptmp, z_full[0], phere)
    else:
        b.init_and(ptmp, z_full[slot], aux)
        b.del_and(aux, z_full[slot - 1], phere)
        b.del_and(ptmp, z_full[slot], aux)
    b.x(z_full[slot])
    _emit_eq_const(b, gap_cnt, g, sflag, uncompute=False)
    b.del_and(rep_r, sflag, ptmp)
    _emit_eq_const(b, gap_cnt, g, sflag, uncompute=True)


def _emit_bm_fwd_d2_v7(
    b, S, sig, tau, d_reg, gap_cnt, z_ids, z_full, stack_ids, stack_vals, full,
    ell, n, margin, tmp, sc18, delta, alpha, ainv, mult, nz, ret, pushed, sflag, ptmp, phere, rep_r,
    max_flush: int = 2,
):
    D = len(stack_ids)
    Dz = len(z_ids)
    d_sign = d_reg[-1]
    b.x(sig[0][0])
    b.x(tau[0][0])
    for r in range(n):
        tau[:] = [tau[-1]] + tau[:-1]
        k_r = _bm_round_k(r, ell, margin)
        k_lim = min(k_r + 1, r + 1)
        if r == 0:
            for k in range(12):
                b.cx(S[0][k], delta[k])
        else:
            for i in range(k_lim):
                emit_bilinear_xor(b, sig[i], S[r - i], delta, GF12_TERMS_42, tmp)
        _emit_is_nonzero(b, delta, nz, uncompute=False)
        b.x(d_sign)
        b.init_and(nz, d_sign, rep_r)
        b.x(d_sign)
        if r > 0:
            b.init_and(nz, d_sign, ret)

        emit_bilinear_xor(b, delta, sig[0], alpha, GF12_TERMS_42, tmp)
        emit_gf12_42_hybrid_inv_and_clear(b, alpha, ainv, sc18, tmp, uncompute=False)
        _emit_xor_reg_ctrl(b, rep_r, ainv, mult)
        if r > 0:
            _emit_xor_reg_ctrl(b, ret, alpha, mult)

        for i in range(k_r + 1):
            _emit_cswap_reg(b, rep_r, sig[i], tau[i])
        for i in range(k_r + 1):
            emit_bilinear_xor(b, mult, tau[i], sig[i], GF12_TERMS_42, tmp)

        if r > 0:
            _emit_xor_reg_ctrl(b, ret, alpha, mult)
        _emit_xor_reg_ctrl(b, rep_r, ainv, mult)
        emit_gf12_42_hybrid_inv_and_clear(b, alpha, ainv, sc18, tmp, uncompute=True)
        _emit_cswap_reg(b, rep_r, sig[0], tau[0])
        emit_bilinear_xor(b, delta, sig[0], alpha, GF12_TERMS_42, tmp)
        _emit_cswap_reg(b, rep_r, sig[0], tau[0])

        if r > 0:
            for slot in range(D):
                b.x(full[slot])
                b.x(pushed)
                b.init_and(ret, pushed, ptmp)
                b.init_and(ptmp, full[slot], phere)
                b.del_and(ret, pushed, ptmp)
                b.x(pushed)
                b.x(full[slot])
                for bi in range(len(stack_ids[slot])):
                    if (r >> bi) & 1:
                        b.cx(phere, stack_ids[slot][bi])
                _emit_xor_reg_ctrl(b, phere, delta, stack_vals[slot])
                b.cx(phere, full[slot])
                b.cx(phere, pushed)
                _emit_eq_const(b, stack_ids[slot], r, phere, uncompute=True)
            for slot in range(D):
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=False)
                b.cx(sflag, pushed)
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=True)
            for slot in range(D):
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=False)
                _emit_xor_reg_ctrl(b, sflag, stack_vals[slot], delta)
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=True)

        emit_gf12_42_hybrid_inv_and_clear(b, sig[0], ainv, sc18, tmp, uncompute=False)
        _emit_xor_reg_ctrl(b, rep_r, ainv, delta)
        emit_gf12_42_hybrid_inv_and_clear(b, sig[0], ainv, sc18, tmp, uncompute=True)

        b.cx(rep_r, nz)
        if r > 0:
            b.cx(ret, nz)
            for slot in range(D):
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=False)
                b.cx(sflag, ret)
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=True)

        _emit_ctrl_negate_2s(b, rep_r, d_reg)
        _emit_inc_dec_unctrl(b, d_reg, sub=False)

        # Compress rep_r -> (gap_cnt, z_ids, z_full) and clear rep_r to |0>!
        # Note: `nz` is cleanly |0> here, so pass `nz` as `aux`!
        for g in range(max_flush, 0, -1):
            if r < g:
                continue
            z_val = r - g
            for slot in range(Dz):
                _emit_gap_push_step_fwd(b, g, z_val, rep_r, gap_cnt, z_ids, z_full, slot, sflag, ptmp, phere, nz, ainv[:5])
        b.x(rep_r)
        _emit_ctrl_inc_dec(b, rep_r, gap_cnt, sub=False)
        b.x(rep_r)
        _emit_is_zero_tmp(b, gap_cnt, sflag, uncompute=False)
        b.cx(sflag, rep_r)
        _emit_is_zero_tmp(b, gap_cnt, sflag, uncompute=True)


def _emit_bm_rev_d2_v7(
    b, S, sig, tau, d_reg, gap_cnt, z_ids, z_full, stack_ids, stack_vals, full,
    ell, n, margin, tmp, sc18, delta, alpha, ainv, mult, nz, ret, pushed, sflag, ptmp, phere, rep_r,
    max_flush: int = 2,
):
    D = len(stack_ids)
    Dz = len(z_ids)
    d_sign = d_reg[-1]
    for r in range(n - 1, -1, -1):
        k_r = _bm_round_k(r, ell, margin)
        k_lim = min(k_r + 1, r + 1)

        # Recompute rep_r from (gap_cnt == 0) and invert gap flush!
        _emit_is_zero_tmp(b, gap_cnt, sflag, uncompute=False)
        b.cx(sflag, rep_r)
        _emit_is_zero_tmp(b, gap_cnt, sflag, uncompute=True)
        b.x(rep_r)
        _emit_ctrl_inc_dec(b, rep_r, gap_cnt, sub=True)
        b.x(rep_r)
        for g in range(1, max_flush + 1):
            if r < g:
                continue
            z_val = r - g
            for slot in range(Dz - 1, -1, -1):
                _emit_gap_push_step_rev(b, g, z_val, rep_r, gap_cnt, z_ids, z_full, slot, sflag, ptmp, phere, nz, ainv[:5])

        _emit_inc_dec_unctrl(b, d_reg, sub=True)
        _emit_ctrl_negate_2s(b, rep_r, d_reg)

        if r > 0:
            for slot in range(D):
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=False)
                b.cx(sflag, ret)
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=True)
            b.cx(ret, nz)
        b.cx(rep_r, nz)

        emit_gf12_42_hybrid_inv_and_clear(b, sig[0], ainv, sc18, tmp, uncompute=False)
        _emit_xor_reg_ctrl(b, rep_r, ainv, delta)
        emit_gf12_42_hybrid_inv_and_clear(b, sig[0], ainv, sc18, tmp, uncompute=True)

        if r > 0:
            for slot in range(D):
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=False)
                _emit_xor_reg_ctrl(b, sflag, stack_vals[slot], delta)
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=True)
            for slot in range(D):
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=False)
                b.cx(sflag, pushed)
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=True)
            for slot in range(D - 1, -1, -1):
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=False)
                b.cx(sflag, pushed)
                b.cx(sflag, full[slot])
                _emit_xor_reg_ctrl(b, sflag, delta, stack_vals[slot])
                for bi in range(len(stack_ids[slot])):
                    if (r >> bi) & 1:
                        b.cx(sflag, stack_ids[slot][bi])
                b.x(full[slot])
                b.x(pushed)
                b.init_and(ret, pushed, ptmp)
                b.del_and(ptmp, full[slot], sflag)
                b.del_and(ret, pushed, ptmp)
                b.x(pushed)
                b.x(full[slot])

        _emit_cswap_reg(b, rep_r, sig[0], tau[0])
        emit_bilinear_xor(b, delta, sig[0], alpha, GF12_TERMS_42, tmp)
        _emit_cswap_reg(b, rep_r, sig[0], tau[0])
        emit_gf12_42_hybrid_inv_and_clear(b, alpha, ainv, sc18, tmp, uncompute=False)
        _emit_xor_reg_ctrl(b, rep_r, ainv, mult)
        if r > 0:
            _emit_xor_reg_ctrl(b, ret, alpha, mult)

        for i in range(k_r + 1):
            emit_bilinear_xor(b, mult, tau[i], sig[i], GF12_TERMS_42, tmp)
        for i in range(k_r + 1):
            _emit_cswap_reg(b, rep_r, sig[i], tau[i])

        if r > 0:
            _emit_xor_reg_ctrl(b, ret, alpha, mult)
        _emit_xor_reg_ctrl(b, rep_r, ainv, mult)
        emit_gf12_42_hybrid_inv_and_clear(b, alpha, ainv, sc18, tmp, uncompute=True)
        emit_bilinear_xor(b, delta, sig[0], alpha, GF12_TERMS_42, tmp)

        if r > 0:
            b.del_and(nz, d_sign, ret)
        b.x(d_sign)
        b.del_and(nz, d_sign, rep_r)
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


def _emit_inplace_omega_unnorm_42(
    b: km.CircuitBuilder,
    S: list[list[km.q]],
    sig: list[list[km.q]],
    sig0_inv: list[km.q],
    alpha: list[km.q],
    sc18: list[km.q],
    ell: int,
    tmp: km.q,
    *,
    reverse: bool = False,
) -> None:
    """Compute/uncompute ONLY om[0..ell-1] = (S * sig) mod z^ell in-place in S[0..ell-1]!

    Skips S[ell..n-1] completely (-2,450 muls = -102,900T vs dqi_v6!) and avoids
    normalizing sig[1..ell] (so sig0_save(12q) is NOT kept during Chien search!).
    """
    emit_gf12_42_hybrid_inv_and_clear(b, sig[0], sig0_inv, sc18, tmp, uncompute=False)
    if not reverse:
        for k in range(ell - 1, -1, -1):
            emit_bilinear_xor(b, S[k], sig[0], alpha, GF12_TERMS_42, tmp)
            for j in range(12):
                b.swap(S[k][j], alpha[j])
            emit_bilinear_xor(b, S[k], sig0_inv, alpha, GF12_TERMS_42, tmp)
            for i in range(1, k + 1):
                emit_bilinear_xor(b, sig[i], S[k - i], S[k], GF12_TERMS_42, tmp)
    else:
        for k in range(ell):
            for i in range(1, k + 1):
                emit_bilinear_xor(b, sig[i], S[k - i], S[k], GF12_TERMS_42, tmp)
            emit_bilinear_xor(b, S[k], sig0_inv, alpha, GF12_TERMS_42, tmp)
            for j in range(12):
                b.swap(S[k][j], alpha[j])
            emit_bilinear_xor(b, S[k], sig[0], alpha, GF12_TERMS_42, tmp)
    emit_gf12_42_hybrid_inv_and_clear(b, sig[0], sig0_inv, sc18, tmp, uncompute=True)


def build_dqi_v7(
    *,
    m: int = 4095,
    n: int = 70,
    ell: int = 35,
    adaptive_margin: int | None = 1,
    tau_extra: int = 1,
    stack_depth: int = 2,
    compress_rep: bool = True,
    d_zero: int = 4,
    max_flush: int = 1,
    progress: bool = False,
) -> km.Circuit:
    assert n == 2 * ell
    t0 = time.perf_counter()

    F = km.GF2Field(12)
    alpha_42 = _apply_mat_vec(TO_42, F.primitive_element, 12)
    alpha_inv_42 = gf12_42_inv(alpha_42)

    b = km.CircuitBuilder()
    S = [list(b.create_quantum_register(12, f"S{i}")) for i in range(n)]
    E_bits = [list(b.create_classical_register(12, f"E{j}")) for j in range(m)]

    sig = [list(b.alloc_qubits(12)) for _ in range(ell + 1)]
    tau = [list(b.alloc_qubits(12)) for _ in range(ell + 1 + tau_extra)]
    d_bits = ell.bit_length() + 1
    d_reg = list(b.alloc_qubits(d_bits))
    id_bits = max(2, n.bit_length())
    stack_ids = [list(b.alloc_qubits(id_bits)) for _ in range(stack_depth)]
    stack_vals = [list(b.alloc_qubits(12)) for _ in range(stack_depth)]
    full = list(b.alloc_qubits(stack_depth))

    if compress_rep:
        gap_cnt = list(b.alloc_qubits(id_bits))
        z_ids = [list(b.alloc_qubits(id_bits)) for _ in range(d_zero)]
        z_full = list(b.alloc_qubits(d_zero))
        rep_flags = None
    else:
        gap_cnt = z_ids = z_full = None
        rep_flags = list(b.alloc_qubits(n))

    # Shared BM scratch (ALL freed BEFORE Chien allocates sc60!).
    tmp = b.alloc_qubits(1)[0]
    sc18 = list(b.alloc_qubits(18))
    delta = list(b.alloc_qubits(12))
    alpha = list(b.alloc_qubits(12))
    ainv = list(b.alloc_qubits(12))
    mult = list(b.alloc_qubits(12))
    nz = b.alloc_qubits(1)[0]
    ret = b.alloc_qubits(1)[0]
    pushed = b.alloc_qubits(1)[0]
    sflag = b.alloc_qubits(1)[0]
    ptmp = b.alloc_qubits(1)[0]
    phere = b.alloc_qubits(1)[0]
    rep_r = b.alloc_qubits(1)[0] if compress_rep else None

    for i in range(n):
        emit_linear_inplace(b, S[i], TO_42)

    if compress_rep:
        _emit_bm_fwd_d2_v7(
            b, S, sig, tau, d_reg, gap_cnt, z_ids, z_full, stack_ids, stack_vals, full,
            ell, n, adaptive_margin, tmp, sc18, delta, alpha, ainv, mult, nz, ret, pushed, sflag, ptmp, phere, rep_r,
            max_flush=max_flush,
        )
    else:
        _emit_bm_fwd_d2_hybrid(
            b, S, sig, tau, d_reg, rep_flags, stack_ids, stack_vals, full, ell, n, adaptive_margin,
            tmp, sc18, delta, alpha, ainv, mult, nz, ret, pushed, sflag, ptmp, phere,
        )
    if progress:
        print(f"  Stage 2 (BM fwd D={stack_depth}, compress_rep={compress_rep}) built in {time.perf_counter()-t0:.2f}s")

    # Truncated unnormalized omega in S[0..ell-1] (-102,900T, frees sig0_save(12q)!).
    _emit_inplace_omega_unnorm_42(b, S, sig, ainv, alpha, sc18, ell, tmp, reverse=False)
    if progress:
        print(f"  Stage 3 (truncated unnorm omega) built in {time.perf_counter()-t0:.2f}s")

    # Free ALL BM scratch before Chien!
    if compress_rep:
        b.free(rep_r)
    b.free(phere); b.free(ptmp); b.free(sflag); b.free(pushed); b.free(ret); b.free(nz)
    b.free(km.array(mult)); b.free(km.array(ainv)); b.free(km.array(alpha)); b.free(km.array(delta)); b.free(km.array(sc18))

    om = S[:ell]
    for i in range(ell + 1):
        emit_linear_inplace(b, sig[i], M_42_TO_TOW)
    for i in range(ell):
        emit_linear_inplace(b, om[i], M_42_TO_TOW)

    ainv_pows = [1] * (ell + 2)
    for i in range(1, ell + 2):
        ainv_pows[i] = gf12_42_mul(ainv_pows[i - 1], alpha_inv_42)
    adv_mats_tow = [
        _gf2_mat_mul(_gf2_mat_mul(M_42_TO_TOW, _mul_const_mat_42(ainv_pows[i]), 12), M_TOW_TO_42, 12)
        for i in range(ell + 2)
    ]

    # Zero-register in-place Chien accumulators (ev_sig -> sig[0], ev_om -> om[0], ev_den -> sig[1])!
    # Total Chien scratch = flag(1) + tree(10) + sc60(60) + tmp(1) = 72q (vs 108q in v6!).
    flag = b.alloc_qubits(1)[0]
    tree = list(b.alloc_qubits(10))
    sc60 = list(b.alloc_qubits(60))

    for j in range(m):
        # 1. ev_sig in sig[0] -> flag
        for i in range(1, ell + 1):
            for k in range(12):
                b.cx(sig[i][k], sig[0][k])
        _emit_is_zero_keep_tree(b, sig[0], flag, tree, uncompute=False)
        for i in range(1, ell + 1):
            for k in range(12):
                b.cx(sig[i][k], sig[0][k])

        # 2. ev_om in om[0], ev_den in sig[1]
        for i in range(1, ell):
            for k in range(12):
                b.cx(om[i][k], om[0][k])
        for i in range(3, ell + 1, 2):
            for k in range(12):
                b.cx(sig[i][k], sig[1][k])

        # 3. 72T zero-AB Forney phase (0T rev!)
        emit_zero_ab_forney_phase_tower(b, flag, om[0], sig[1], E_bits[j], sc60, tmp)

        # 4. Restore sig[1], om[0] (0T!)
        for i in range(3, ell + 1, 2):
            for k in range(12):
                b.cx(sig[i][k], sig[1][k])
        for i in range(1, ell):
            for k in range(12):
                b.cx(om[i][k], om[0][k])

        # 5. Uncompute flag using sig[0] (0T del_and!)
        for i in range(1, ell + 1):
            for k in range(12):
                b.cx(sig[i][k], sig[0][k])
        _emit_is_zero_keep_tree(b, sig[0], flag, tree, uncompute=True)
        for i in range(1, ell + 1):
            for k in range(12):
                b.cx(sig[i][k], sig[0][k])

        # 6. Advance Chien registers (0T!)
        for i in range(1, ell + 1):
            emit_linear_inplace(b, sig[i], adv_mats_tow[i])
        for i in range(ell):
            emit_linear_inplace(b, om[i], adv_mats_tow[i + 1])

    b.free(km.array(sc60))
    b.free(km.array(tree))
    b.free(flag)

    if m % 4095 != 0:
        for i in range(1, ell + 1):
            mat42 = _mul_const_mat_42(gf12_42_pow(alpha_42, (i * m) % 4095))
            emit_linear_inplace(b, sig[i], _gf2_mat_mul(_gf2_mat_mul(M_42_TO_TOW, mat42, 12), M_TOW_TO_42, 12))
        for i in range(ell):
            mat42 = _mul_const_mat_42(gf12_42_pow(alpha_42, ((i + 1) * m) % 4095))
            emit_linear_inplace(b, om[i], _gf2_mat_mul(_gf2_mat_mul(M_42_TO_TOW, mat42, 12), M_TOW_TO_42, 12))

    for i in range(ell):
        emit_linear_inplace(b, om[i], M_TOW_TO_42)
    for i in range(ell + 1):
        emit_linear_inplace(b, sig[i], M_TOW_TO_42)

    if progress:
        print(f"  Stage 4 (In-place Zero-AB Chien {m} pos) built in {time.perf_counter()-t0:.2f}s")

    # Re-allocate BM scratch for exact uncompute!
    sc18 = list(b.alloc_qubits(18))
    delta = list(b.alloc_qubits(12))
    alpha = list(b.alloc_qubits(12))
    ainv = list(b.alloc_qubits(12))
    mult = list(b.alloc_qubits(12))
    nz = b.alloc_qubits(1)[0]
    ret = b.alloc_qubits(1)[0]
    pushed = b.alloc_qubits(1)[0]
    sflag = b.alloc_qubits(1)[0]
    ptmp = b.alloc_qubits(1)[0]
    phere = b.alloc_qubits(1)[0]
    rep_r = b.alloc_qubits(1)[0] if compress_rep else None

    _emit_inplace_omega_unnorm_42(b, S, sig, ainv, alpha, sc18, ell, tmp, reverse=True)

    if compress_rep:
        _emit_bm_rev_d2_v7(
            b, S, sig, tau, d_reg, gap_cnt, z_ids, z_full, stack_ids, stack_vals, full,
            ell, n, adaptive_margin, tmp, sc18, delta, alpha, ainv, mult, nz, ret, pushed, sflag, ptmp, phere, rep_r,
            max_flush=max_flush,
        )
    else:
        _emit_bm_rev_d2_hybrid(
            b, S, sig, tau, d_reg, rep_flags, stack_ids, stack_vals, full, ell, n, adaptive_margin,
            tmp, sc18, delta, alpha, ainv, mult, nz, ret, pushed, sflag, ptmp, phere,
        )

    for i in range(n):
        emit_linear_inplace(b, S[i], FROM_42)

    if progress:
        print(f"  Total build time: {time.perf_counter()-t0:.2f}s")
    return b.finish_circuit()


if __name__ == "__main__":
    import sys
    import numpy as np
    from verifiers import (
        FieldTables,
        ProblemSpecDQI,
        _values_to_bool_matrix,
        clopper_pearson_upper_bound,
        optimal_dqi_weights,
        repetition_overhead,
        verify_dqi,
    )

    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    # 1. Small tests for BOTH compress_rep=False and compress_rep=True!
    for cr in (False, True):
        for mm, nn, ell in ((15, 6, 3), (63, 14, 7)):
            c_s = build_dqi_v7(m=mm, n=nn, ell=ell, adaptive_margin=1, tau_extra=1, stack_depth=2, compress_rep=cr, d_zero=2, max_flush=2)
            st_s = c_s.operation_statistics()
            p_s = f"/tmp/dqi_v7_test_{mm}_{int(cr)}.kmb"
            c_s.to_file(p_s)
            spec_s = ProblemSpecDQI(m=mm, n=nn, degree=12, r=2016, num_shots=1024)
            res_s = verify_dqi(p_s, spec_s, seed=2026, max_workers=1, log2_delta=-20)
            os.remove(p_s)
            print(f"  PASS ({mm},{nn},{ell}) cr={cr}: Q={res_s['num_qubits']} Toff={st_s.num_toffoli_like:,} val_err={res_s['value_errors']} ph_err={res_s['phase_errors']} ({res_s['seconds']:.1f}s)")
            assert res_s["value_errors"] + res_s["phase_errors"] <= (1 if mm == 63 else 0)
    if mode == "test":
        sys.exit(0)

    # 2. Build FULL RS(4095, 4025) dqi_v7 (d_zero=4, max_flush=1 -> 0/50k rep overflows!).
    print("\nBuilding FULL RS(4095, 4025) dqi_v7 (truncated unnorm omega + in-place Chien + rep compression dz=4 mf=1)...")
    c = build_dqi_v7(m=4095, n=70, ell=35, adaptive_margin=1, tau_extra=1, stack_depth=2, compress_rep=True, d_zero=4, max_flush=1, progress=True)
    st = c.operation_statistics()
    S0 = 1.19126 * (c.num_qubits ** 2) * st.num_toffoli_like
    print(f"FULL v7: Q={c.num_qubits}, Toff={st.num_toffoli_like:,}, ops={len(c):,}, est_S(k=0)={S0:.4e} ({2.4441e13/S0:.2f}x)")
    path = "artifacts/dqi_v7_full.kmb"
    c.to_file(path)
    print(f"Saved {path}: {os.path.getsize(path)/1e6:.1f} MB")

    # 3. Verify on 16,384 real DQI shots (64 x 256, matching v1 baseline N!)
    F = km.GF2Field(12); tables = FieldTables(F)
    amps = optimal_dqi_weights(4095, 35, 12, 2016)
    w_probs = amps * amps; w_probs /= w_probs.sum()
    regs = dict(c.register_data)
    syn_ids = set()
    for i in range(70):
        for q in regs[f"S{i}"]: syn_ids.add(int(str(q)[1:]))
    scratch = km.array([km.q(q) for q in range(c.num_qubits) if q not in syn_ids])
    rng = np.random.default_rng(2026)
    N_batches = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    bs = 256; total_target = N_batches * bs; t0 = time.perf_counter()
    val_err = 0; ph_err = 0; total = 0
    for b_idx in range(N_batches):
        syn = np.zeros((bs, 70), dtype=np.int32)
        mbuc = rng.integers(0, 4096, size=(bs, 4095), dtype=np.int32)
        exp_ph = np.zeros(bs, dtype=bool)
        wts = rng.choice(len(w_probs), size=bs, p=w_probs)
        for sh in range(bs):
            w = int(wts[sh])
            if w == 0: continue
            pos = rng.choice(4095, size=w, replace=False)
            vals = rng.integers(1, 4096, size=w, dtype=np.int32)
            p = 0
            for pi, vi in zip(pos, vals):
                p ^= (int(vi) & int(mbuc[sh, int(pi)])).bit_count() & 1
                lv = int(tables.log[int(vi)])
                for si in range(70):
                    syn[sh, si] ^= int(tables.antilog[(lv + (si + 1) * int(pi)) % 4095])
            exp_ph[sh] = bool(p)
        sim = km.Simulator(batch_size=bs, seed=3000 + b_idx, counting_operations=True)
        for i in range(70): sim.write_across_shots(regs[f"S{i}"], _values_to_bool_matrix(syn[:, i], 12))
        for j in range(4095): sim.write_across_shots(regs[f"E{j}"], _values_to_bool_matrix(mbuc[:, j], 12))
        sim.do(c)
        bad_v = np.zeros(bs, dtype=bool)
        for i in range(70):
            bad_v |= np.any(sim.read_across_shots(regs[f"S{i}"]) != _values_to_bool_matrix(syn[:, i], 12), axis=0)
        for v in sim.read_across_shots(scratch, out=int):
            if v:
                for sh in range(bs):
                    if (v >> sh) & 1: bad_v[sh] = True
        bad_p = (sim.read_phase_flipped_across_shots() ^ exp_ph) & (~bad_v)
        val_err += int(bad_v.sum()); ph_err += int(bad_p.sum()); total += bs
        if b_idx in (0, 3, 7, 15, 31, 63) or b_idx == N_batches - 1:
            ep = clopper_pearson_upper_bound(val_err + ph_err, total)
            R = repetition_overhead(ep) if ep < 1/16 else float("inf")
            S_m = R * (c.num_qubits ** 2) * st.num_toffoli_like
            print(f"  [{total:5d}/{total_target}] val_err={val_err}, ph_err={ph_err}, eps+={ep:.5f}, R={R:.4f}, S={S_m:.4e} ({2.4441e13/S_m:.2f}x), elapsed={time.perf_counter()-t0:.1f}s")
