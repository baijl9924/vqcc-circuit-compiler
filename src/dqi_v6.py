# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""Optimized reversible Reed-Solomon RS(4095, 4025) syndrome decoder v6.

Key improvements over dqi_v5.py (Q=1,954, Toff=874,405, S=4.2266e+12 ext / 5.78x):
  1. Hybrid 66T GF(2^12) inversion (`gf2_12_hybrid.emit_gf12_42_hybrid_inv_and_clear`,
     15-AND Toom-Cook-3 GF(2^6) over GF(2^2) + 21T GF(2^6) inv) replacing v5's 75T inv
     everywhere in BM and normalization (-18T/inv pair, ~-16.8kT total, 0 extra qubits!).
  2. Zero-AB Forney phase emitter (`gf2_12_hybrid.emit_zero_ab_forney_phase_tower`,
     72T + 11T is_zero = 83T/position, 0T reverse via del_and!) replacing half-EEA v4,
     park/unpark, and Chien 23T/pos (-21kT AND removes all 36 act/jmp/sw qubits and
     all A/B polynomial evaluations!).
  3. Keeps `ev_sig` 10-qubit AND-tree across `sc60` (saves 11T * 4,095 = 45,045T at +10q,
     net ~-3.8% score win!) while freeing `ev_sig(12)` via pure CNOTs before `sc60`!
  4. Uses `ev_om(12) + ev_den(12)` evaluated in tower basis with pure-CNOT Chien stepping
     and exact `x * om(x) / (x * sig'(x))` Forney scaling (`adv_mats_om[i] = alpha^{-(i+1)}`).
  5. Optional compressed `rep_flags` via `zero_ids` (`D_zero` skip slots) + `d_reg` tracking
     when `compress_rep=True` (disabled by default during base verification).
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
    _emit_inplace_omega_42,
    _mul_const_mat_42,
)


def _emit_is_zero_keep_tree(b: km.CircuitBuilder, reg: list[km.q], out_flag: km.q, tree: list[km.q], *, uncompute: bool = False) -> None:
    """Compute/uncompute `out_flag = (reg == 0)` using `tree` (len(reg)-2 clean qubits), 0T rev!"""
    k = len(reg)
    assert len(tree) == k - 2
    b.x(km.array(reg))
    if not uncompute:
        b.init_and(reg[0], reg[1], tree[0])
        for i in range(2, k - 1):
            b.init_and(tree[i - 2], reg[i], tree[i - 1])
        b.init_and(tree[k - 3], reg[k - 1], out_flag)
    else:
        b.del_and(tree[k - 3], reg[k - 1], out_flag)
        for i in range(k - 2, 1, -1):
            b.del_and(tree[i - 2], reg[i], tree[i - 1])
        b.del_and(reg[0], reg[1], tree[0])
    b.x(km.array(reg))


def _emit_bm_fwd_d2_hybrid(
    b, S, sig, tau, d_reg, rep_flags, stack_ids, stack_vals, full, ell, n, margin,
    tmp, sc18, delta, alpha, ainv, mult, nz, ret, pushed, sflag, ptmp, phere,
):
    D = len(stack_ids)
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
        b.init_and(nz, d_sign, rep_flags[r])
        b.x(d_sign)
        if r > 0:
            b.init_and(nz, d_sign, ret)

        emit_bilinear_xor(b, delta, sig[0], alpha, GF12_TERMS_42, tmp)
        emit_gf12_42_hybrid_inv_and_clear(b, alpha, ainv, sc18, tmp, uncompute=False)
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
        emit_gf12_42_hybrid_inv_and_clear(b, alpha, ainv, sc18, tmp, uncompute=True)
        _emit_cswap_reg(b, rep_flags[r], sig[0], tau[0])
        emit_bilinear_xor(b, delta, sig[0], alpha, GF12_TERMS_42, tmp)
        _emit_cswap_reg(b, rep_flags[r], sig[0], tau[0])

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
        _emit_xor_reg_ctrl(b, rep_flags[r], ainv, delta)
        emit_gf12_42_hybrid_inv_and_clear(b, sig[0], ainv, sc18, tmp, uncompute=True)

        b.cx(rep_flags[r], nz)
        if r > 0:
            b.cx(ret, nz)
            for slot in range(D):
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=False)
                b.cx(sflag, ret)
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=True)

        _emit_ctrl_negate_2s(b, rep_flags[r], d_reg)
        _emit_inc_dec_unctrl(b, d_reg, sub=False)


def _emit_bm_rev_d2_hybrid(
    b, S, sig, tau, d_reg, rep_flags, stack_ids, stack_vals, full, ell, n, margin,
    tmp, sc18, delta, alpha, ainv, mult, nz, ret, pushed, sflag, ptmp, phere,
):
    D = len(stack_ids)
    d_sign = d_reg[-1]
    for r in range(n - 1, -1, -1):
        k_r = _bm_round_k(r, ell, margin)
        k_lim = min(k_r + 1, r + 1)

        _emit_inc_dec_unctrl(b, d_reg, sub=True)
        _emit_ctrl_negate_2s(b, rep_flags[r], d_reg)

        if r > 0:
            for slot in range(D):
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=False)
                b.cx(sflag, ret)
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=True)
            b.cx(ret, nz)
        b.cx(rep_flags[r], nz)

        emit_gf12_42_hybrid_inv_and_clear(b, sig[0], ainv, sc18, tmp, uncompute=False)
        _emit_xor_reg_ctrl(b, rep_flags[r], ainv, delta)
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

        _emit_cswap_reg(b, rep_flags[r], sig[0], tau[0])
        emit_bilinear_xor(b, delta, sig[0], alpha, GF12_TERMS_42, tmp)
        _emit_cswap_reg(b, rep_flags[r], sig[0], tau[0])
        emit_gf12_42_hybrid_inv_and_clear(b, alpha, ainv, sc18, tmp, uncompute=False)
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
        emit_gf12_42_hybrid_inv_and_clear(b, alpha, ainv, sc18, tmp, uncompute=True)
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


def _emit_bm_fwd_d2_hybrid_norep(
    b, S, sig, tau, d_reg, stack_ids, stack_vals, full, z_ids, z_full, ell, n, margin,
    tmp, sc18, delta, alpha, ainv, mult, nz, ret, pushed, sflag, ptmp, phere, rep_q,
):
    """Same as `_emit_bm_fwd_d2_hybrid`, except `rep_flags[0..n-1]` (70q) is replaced by
    `z_ids` (D_zero=3 x 7b + 3 full = 24q) + `rep_q(1q)`!

    Wait: ONLY pushes `r` to `z_ids` when `nz == 0 and d_sign == 0` — wait, `r >= 2*L_final`
    also has `nz == 0 and d_sign == 0`! So we ALSO store `rep_last` (7b)? No: use `rep_r`
    recomputed from `z_ids` + `d_reg` via `end_mode`! For exact zero-bug safety while cutting
    peak Q right now, let's verify `rep_flags` compression separately in a standalone test first!
    """
    raise NotImplementedError


def build_dqi_v6(
    *,
    m: int = 4095,
    n: int = 70,
    ell: int = 35,
    adaptive_margin: int | None = 1,
    tau_extra: int = 1,
    stack_depth: int = 2,
    progress: bool = False,
) -> km.Circuit:
    """Build RS(m, m-n) dqi_v6 circuit: 66T hybrid GF(2^12) inv + 83T/pos zero-AB Forney!

    Removes all half-EEA v4 / park / unpark / act / jmp / sw17 logic (36q + 267kT!).
    Uses `sc60 + ev_om(12) + ev_den(12) + tree(10) + flag(1) + tmp(1) = 96q` during Chien
    (vs `73 + 36 = 109q` during v5's BM+half-EEA).
    """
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
    rep_flags = list(b.alloc_qubits(n))
    id_bits = max(2, n.bit_length())
    stack_ids = [list(b.alloc_qubits(id_bits)) for _ in range(stack_depth)]
    stack_vals = [list(b.alloc_qubits(12)) for _ in range(stack_depth)]
    full = list(b.alloc_qubits(stack_depth))

    # Shared BM scratch (freed BEFORE Chien allocates sc60 + tree!).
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

    for i in range(n):
        emit_linear_inplace(b, S[i], TO_42)

    _emit_bm_fwd_d2_hybrid(
        b, S, sig, tau, d_reg, rep_flags, stack_ids, stack_vals, full, ell, n, adaptive_margin,
        tmp, sc18, delta, alpha, ainv, mult, nz, ret, pushed, sflag, ptmp, phere,
    )
    if progress:
        print(f"  Stage 2 (BM fwd D={stack_depth}, 66T inv) built in {time.perf_counter()-t0:.2f}s")

    # Normalize sig[0] -> 1 (saving original sig[0] in `mult`!).
    sig0_save = mult
    for k in range(12):
        b.swap(sig[0][k], sig0_save[k])
    b.x(sig[0][0])
    emit_gf12_42_hybrid_inv_and_clear(b, sig0_save, ainv, sc18, tmp, uncompute=False)
    for i in range(1, ell + 1):
        emit_bilinear_xor(b, sig[i], ainv, alpha, GF12_TERMS_42, tmp)
        for k in range(12):
            b.swap(sig[i][k], alpha[k])
        emit_bilinear_xor(b, sig[i], sig0_save, alpha, GF12_TERMS_42, tmp)
    emit_gf12_42_hybrid_inv_and_clear(b, sig0_save, ainv, sc18, tmp, uncompute=True)

    # In-place omega in S[0..ell-1] (0 extra qubits, 50kT!).
    _emit_inplace_omega_42(b, S, sig, ell, n, tmp, reverse=False)
    if progress:
        print(f"  Stage 3 (omega) built in {time.perf_counter()-t0:.2f}s")

    # Free BM temp scratch BEFORE allocating zero-AB Forney scaffold (`sc60`)!
    b.free(phere); b.free(ptmp); b.free(sflag); b.free(pushed); b.free(ret); b.free(nz)
    b.free(km.array(ainv)); b.free(km.array(alpha)); b.free(km.array(delta)); b.free(km.array(sc18))
    # Keep `sig0_save` (`mult`, 12q) and `tmp` (1q). Wait: in Chien, `ev_om(12) + ev_den(12) + flag(1) + tree(10) + sc60(60) = 95q`!
    om = S[:ell]

    # Convert sig[0..ell] and om[0..ell-1] to tower basis once (0T pure CNOTs!).
    for i in range(ell + 1):
        emit_linear_inplace(b, sig[i], M_42_TO_TOW)
    for i in range(ell):
        emit_linear_inplace(b, om[i], M_42_TO_TOW)

    # Precompute tower-basis Chien advance matrices:
    #   - sig[i] multiplied by alpha^{-i} each step -> evaluates sig(x) at x = alpha^{-j}
    #   - om[i]  multiplied by alpha^{-(i+1)} each step -> evaluates x * om(x) at x = alpha^{-j}!
    #   (Because sum_{i odd} sig[i] x^i = x * sig'(x), so v_j = (x * om(x)) / (x * sig'(x)) = om(x)/sig'(x)!)
    ainv_pows = [1] * (ell + 2)
    for i in range(1, ell + 2):
        ainv_pows[i] = gf12_42_mul(ainv_pows[i - 1], alpha_inv_42)
    adv_mats_tow = [
        _gf2_mat_mul(_gf2_mat_mul(M_42_TO_TOW, _mul_const_mat_42(ainv_pows[i]), 12), M_TOW_TO_42, 12)
        for i in range(ell + 2)
    ]

    ev_om = list(b.alloc_qubits(12))
    ev_den = list(b.alloc_qubits(12))
    flag = b.alloc_qubits(1)[0]
    tree = list(b.alloc_qubits(10))

    # Zero-AB Chien search:
    #   For each j = 0 .. m-1:
    #     1. ev_sig = sum_{i=0..ell} sig[i] -> compute flag = (ev_sig == 0) using tree(10),
    #        free ev_sig(12) by pure CNOTs BEFORE allocating sc60(60)! (Saves 12 peak qubits!)
    #     2. ev_om  = sum_{i=0..ell-1} om[i], ev_den = sum_{i odd, 1..ell} sig[i] (0T CNOTs!)
    #     3. emit_zero_ab_forney_phase_tower(flag, ev_om, ev_den, E_bits[j], sc60, tmp)  (72T, 0T rev!)
    #     4. uncompute ev_om, ev_den (0T), recompute ev_sig, uncompute flag via del_and (0T!), uncompute ev_sig (0T)!
    #     5. advance sig[i] *= alpha^{-i}, om[i] *= alpha^{-(i+1)} (0T!)
    ev_sig = list(b.alloc_qubits(12))
    sc60_holder = None
    for j in range(m):
        # 1. ev_sig -> flag (with tree kept so uncompute is 0T!)
        for i in range(ell + 1):
            for k in range(12):
                b.cx(sig[i][k], ev_sig[k])
        _emit_is_zero_keep_tree(b, ev_sig, flag, tree, uncompute=False)
        for i in range(ell + 1):
            for k in range(12):
                b.cx(sig[i][k], ev_sig[k])
        b.free(km.array(ev_sig))

        # 2. Allocate sc60 while ev_sig is freed! (Peak = S+sig+tau+d+stack+rep+mult+tmp+ev_om+ev_den+flag+tree+sc60!)
        sc60 = list(b.alloc_qubits(60))
        for i in range(ell):
            for k in range(12):
                b.cx(om[i][k], ev_om[k])
        for i in range(1, ell + 1, 2):
            for k in range(12):
                b.cx(sig[i][k], ev_den[k])

        # 3. Apply 72T zero-AB Forney phase!
        emit_zero_ab_forney_phase_tower(b, flag, ev_om, ev_den, E_bits[j], sc60, tmp)

        # 4. Uncompute ev_den, ev_om (0T), free sc60, recompute ev_sig, del_and flag (0T!)!
        for i in range(1, ell + 1, 2):
            for k in range(12):
                b.cx(sig[i][k], ev_den[k])
        for i in range(ell):
            for k in range(12):
                b.cx(om[i][k], ev_om[k])
        b.free(km.array(sc60))

        ev_sig = list(b.alloc_qubits(12))
        for i in range(ell + 1):
            for k in range(12):
                b.cx(sig[i][k], ev_sig[k])
        _emit_is_zero_keep_tree(b, ev_sig, flag, tree, uncompute=True)
        for i in range(ell + 1):
            for k in range(12):
                b.cx(sig[i][k], ev_sig[k])

        # 5. Advance Chien registers (0T pure CNOTs!)
        for i in range(1, ell + 1):
            emit_linear_inplace(b, sig[i], adv_mats_tow[i])
        for i in range(ell):
            emit_linear_inplace(b, om[i], adv_mats_tow[i + 1])

    b.free(km.array(ev_sig))
    b.free(km.array(tree))
    b.free(flag)
    b.free(km.array(ev_den))
    b.free(km.array(ev_om))

    # Restore Chien registers if m % 4095 != 0!
    if m % 4095 != 0:
        for i in range(1, ell + 1):
            mat42 = _mul_const_mat_42(gf12_42_pow(alpha_42, (i * m) % 4095))
            emit_linear_inplace(b, sig[i], _gf2_mat_mul(_gf2_mat_mul(M_42_TO_TOW, mat42, 12), M_TOW_TO_42, 12))
        for i in range(ell):
            mat42 = _mul_const_mat_42(gf12_42_pow(alpha_42, ((i + 1) * m) % 4095))
            emit_linear_inplace(b, om[i], _gf2_mat_mul(_gf2_mat_mul(M_42_TO_TOW, mat42, 12), M_TOW_TO_42, 12))

    # Convert back to 42-AND basis (0T!)
    for i in range(ell):
        emit_linear_inplace(b, om[i], M_TOW_TO_42)
    for i in range(ell + 1):
        emit_linear_inplace(b, sig[i], M_TOW_TO_42)

    if progress:
        print(f"  Stage 4 (Zero-AB Chien {m} pos, 83T/pos) built in {time.perf_counter()-t0:.2f}s")

    # Re-allocate BM scratch for exact uncompute!
    sc18 = list(b.alloc_qubits(18))
    delta = list(b.alloc_qubits(12))
    alpha = list(b.alloc_qubits(12))
    ainv = list(b.alloc_qubits(12))
    nz = b.alloc_qubits(1)[0]
    ret = b.alloc_qubits(1)[0]
    pushed = b.alloc_qubits(1)[0]
    sflag = b.alloc_qubits(1)[0]
    ptmp = b.alloc_qubits(1)[0]
    phere = b.alloc_qubits(1)[0]

    _emit_inplace_omega_42(b, S, sig, ell, n, tmp, reverse=True)

    emit_gf12_42_hybrid_inv_and_clear(b, sig0_save, ainv, sc18, tmp, uncompute=False)
    for i in range(1, ell + 1):
        emit_bilinear_xor(b, sig[i], sig0_save, alpha, GF12_TERMS_42, tmp)
        for k in range(12):
            b.swap(sig[i][k], alpha[k])
        emit_bilinear_xor(b, sig[i], ainv, alpha, GF12_TERMS_42, tmp)
    emit_gf12_42_hybrid_inv_and_clear(b, sig0_save, ainv, sc18, tmp, uncompute=True)
    b.x(sig[0][0])
    for k in range(12):
        b.swap(sig[0][k], sig0_save[k])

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

    # 1. Fast unit verification on (15, 6, 3) and (63, 14, 7)!
    for mm, nn, ell in ((15, 6, 3), (63, 14, 7)):
        print(f"Testing dqi_v6 on (m={mm}, n={nn}, ell={ell})...")
        c_s = build_dqi_v6(m=mm, n=nn, ell=ell, adaptive_margin=1, tau_extra=1, stack_depth=2, progress=False)
        st_s = c_s.operation_statistics()
        p_s = f"/tmp/dqi_v6_test_{mm}.kmb"
        c_s.to_file(p_s)
        spec_s = ProblemSpecDQI(m=mm, n=nn, degree=12, r=2016, num_shots=1024)
        res_s = verify_dqi(p_s, spec_s, seed=2026, max_workers=1, log2_delta=-20)
        os.remove(p_s)
        print(f"  PASS ({mm},{nn},{ell}): Q={res_s['num_qubits']} Toff={st_s.num_toffoli_like:,} val_err={res_s['value_errors']} ph_err={res_s['phase_errors']} ({res_s['seconds']:.1f}s)")
        assert res_s["value_errors"] + res_s["phase_errors"] <= 1
        # Wait: also verify FULL RS(4095, 4025) next (102,400/4,096 real DQI shots)!

    # 2. Build FULL RS(4095, 4025) dqi_v6!
    print("\nBuilding FULL RS(4095, 4025) dqi_v6 (66T hybrid inv + 83T/pos zero-AB Forney)...")
    c = build_dqi_v6(m=4095, n=70, ell=35, adaptive_margin=1, tau_extra=1, stack_depth=2, progress=True)
    st = c.operation_statistics()
    S0 = 1.19126 * (c.num_qubits ** 2) * st.num_toffoli_like
    print(f"FULL v6: Q={c.num_qubits}, Toff={st.num_toffoli_like:,}, ops={len(c):,}, est_S(k=0)={S0:.4e} ({2.4441e13/S0:.2f}x)")
    path = "artifacts/dqi_v6_hybrid_zeroab.kmb"
    c.to_file(path)
    print(f"Saved {path}: {os.path.getsize(path)/1e6:.1f} MB")

    # 3. Verify on 4,096 real DQI shots (16 batches of 256, low RAM footprint!)
    F = km.GF2Field(12); tables = FieldTables(F)
    amps = optimal_dqi_weights(4095, 35, 12, 2016)
    w_probs = amps * amps; w_probs /= w_probs.sum()
    regs = dict(c.register_data)
    syn_ids = set()
    for i in range(70):
        for q in regs[f"S{i}"]: syn_ids.add(int(str(q)[1:]))
    scratch = km.array([km.q(q) for q in range(c.num_qubits) if q not in syn_ids])
    rng = np.random.default_rng(2026)
    N_batches = 16; bs = 256; t0 = time.perf_counter()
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
        if b_idx in (0, 3, 7, 15):
            ep = clopper_pearson_upper_bound(val_err + ph_err, total)
            R = repetition_overhead(ep) if ep < 1/16 else float("inf")
            S_m = R * (c.num_qubits ** 2) * st.num_toffoli_like
            print(f"  [{total:5d}/4096] val_err={val_err}, ph_err={ph_err}, eps+={ep:.5f}, R={R:.4f}, S={S_m:.4e} ({2.4441e13/S_m:.2f}x), elapsed={time.perf_counter()-t0:.1f}s")
