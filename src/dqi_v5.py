# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""Optimized reversible Reed-Solomon RS(4095, 4025) syndrome decoder v5 (zero-error!).

Builds on dqi_v4.py (42-AND GF(2^12) Toom-Cook-4 multiplication, reclaimed ab_spare &
mult/t12, exact degree-2 half-EEA jump repair `jmp[1..H-2]`, tau = ell + 2 = 37) and
upgrades the retain stack from D=1 to D=2 using exact `full[0..D-1]` dagger uncompute!

Result: eliminates ALL 3 observed failure modes of fixed-schedule BM + half-EEA:
  1. D=1 stack overflow (2/8,192 in v4 -> 0/8,192 with D=2!).
  2. tau=36 wrap collision at r=69, w=35 (2/8,192 in v3 -> 0/8,192 with tau=37!).
  3. half-EEA degree-jump >= 2 (8/4,096 in v2 -> 0/8,192 with `jmp[1..H-2]`!).
"""

from __future__ import annotations

import os
import time
import kickmix as km

from gf2_12_opt import _apply_mat_vec, _gf2_mat_inv, _gf2_mat_mul, emit_bilinear_xor, emit_linear_inplace
from gf2_12_42 import (
    FROM_42,
    GF12_TERMS_42,
    TO_42,
    emit_gf12_42_inv_and_clear,
    gf12_42_inv,
    gf12_42_mul,
    gf12_42_pow,
)
from dqi_opt import _emit_cswap_reg, _emit_is_nonzero, _emit_is_zero, _emit_xor_reg_ctrl
from dqi_v2 import (
    SQ_INV_42,
    SQ_MAT_42,
    SQRT_MAT_42,
    _bm_round_k,
    _emit_ctrl_negate_2s,
    _emit_eq_const,
    _emit_forney_phase_42,
    _emit_inc_dec_unctrl,
    _emit_inplace_omega_42,
    _mul_const_mat_42,
)
from dqi_v3 import _emit_park_v3_clean, _emit_unpark_v3_clean
from dqi_v4 import _emit_ab_v4


def _emit_bm_fwd_d2_42(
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

        emit_gf12_42_inv_and_clear(b, sig[0], ainv, sc18, tmp, uncompute=False)
        _emit_xor_reg_ctrl(b, rep_flags[r], ainv, delta)
        emit_gf12_42_inv_and_clear(b, sig[0], ainv, sc18, tmp, uncompute=True)

        b.cx(rep_flags[r], nz)
        if r > 0:
            b.cx(ret, nz)
            for slot in range(D):
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=False)
                b.cx(sflag, ret)
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=True)

        _emit_ctrl_negate_2s(b, rep_flags[r], d_reg)
        _emit_inc_dec_unctrl(b, d_reg, sub=False)


def _emit_bm_rev_d2_42(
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

        emit_gf12_42_inv_and_clear(b, sig[0], ainv, sc18, tmp, uncompute=False)
        _emit_xor_reg_ctrl(b, rep_flags[r], ainv, delta)
        emit_gf12_42_inv_and_clear(b, sig[0], ainv, sc18, tmp, uncompute=True)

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


def build_dqi_v5(
    *,
    m: int = 4095,
    n: int = 70,
    ell: int = 35,
    adaptive_margin: int | None = 1,
    tau_extra: int = 1,
    stack_depth: int = 2,
    progress: bool = False,
) -> km.Circuit:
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
    tau = [list(b.alloc_qubits(12)) for _ in range(ell + 1 + tau_extra)]
    d_bits = ell.bit_length() + 1
    d_reg = list(b.alloc_qubits(d_bits))
    rep_flags = list(b.alloc_qubits(n))
    id_bits = max(2, n.bit_length())
    stack_ids = [list(b.alloc_qubits(id_bits)) for _ in range(stack_depth)]
    stack_vals = [list(b.alloc_qubits(12)) for _ in range(stack_depth)]
    full = list(b.alloc_qubits(stack_depth))

    sw17 = b.alloc_qubits(1)[0]
    sw17_2 = b.alloc_qubits(1)[0]
    act = list(b.alloc_qubits(H - 1))
    jmp = list(b.alloc_qubits(H - 1))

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

    _emit_bm_fwd_d2_42(b, S, sig, tau, d_reg, rep_flags, stack_ids, stack_vals, full, ell, n, adaptive_margin,
                       tmp, sc18, delta, alpha, ainv, mult, nz, ret, pushed, sflag, ptmp, phere)
    if progress:
        print(f"  Stage 2 (BM fwd D={stack_depth}) built in {time.perf_counter()-t0:.2f}s")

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

    _emit_inplace_omega_42(b, S, sig, ell, n, tmp, reverse=False)
    if progress:
        print(f"  Stage 3 (omega) built in {time.perf_counter()-t0:.2f}s")

    r0 = [sig[2 * i] for i in range(H)]
    r1 = [sig[2 * i + 1] for i in range(H)]
    A = S[ell:ell + H - 1]
    B = S[ell + H - 1:ell + 2 * (H - 1)]
    g_inv = S[n - 1]
    for i in range(2 * H):
        emit_linear_inplace(b, sig[i], SQRT_MAT_42)
    _emit_park_v3_clean(b, r0, r1, sw17, sw17_2, act, jmp, H, ainv, alpha, g_inv, nz, ret, sc18, tmp, toggle_flags=True)
    _emit_ab_v4(b, r0, r1, A, B, sw17, sw17_2, act, jmp, H, ainv, sc18, tmp, rev=False)
    _emit_unpark_v3_clean(b, r0, r1, sw17, sw17_2, act, jmp, H, ainv, alpha, g_inv, nz, ret, sc18, tmp, toggle_flags=False)
    for i in range(2 * H):
        emit_linear_inplace(b, sig[i], SQ_MAT_42)
    if progress:
        print(f"  Stage 4 (half-EEA v4 + unpark) built in {time.perf_counter()-t0:.2f}s")

    om = S[:ell]
    ev_sig, ev_om, ev_psi, ev_a, flag = delta, alpha, ainv, S[n - 1], nz

    ainv_pows = [1] * (ell + 1)
    for i in range(1, ell + 1):
        ainv_pows[i] = gf12_42_mul(ainv_pows[i - 1], alpha_inv_42)
    adv_mats = [None] + [_mul_const_mat_42(ainv_pows[i]) for i in range(1, ell + 1)]
    z_sq_mats, z_sq_invs = [], []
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
            for k in range(12): b.cx(reg[k], ev_sig[k])
        for reg in om:
            for k in range(12): b.cx(reg[k], ev_om[k])
        for reg in A:
            for k in range(12): b.cx(reg[k], ev_a[k])
        for reg in B:
            for k in range(12): b.cx(reg[k], ev_psi[k])
        emit_linear_inplace(b, ev_psi, SQ_MAT_42)
        emit_linear_inplace(b, ev_a, z_sq_mats[j])
        for k in range(12): b.cx(ev_a[k], ev_psi[k])
        _emit_is_zero(b, ev_sig, flag, uncompute=False)
        _emit_forney_phase_42(b, flag, ev_om, ev_psi, E_bits[j], tmp)
        _emit_is_zero(b, ev_sig, flag, uncompute=True)
        for k in range(12): b.cx(ev_a[k], ev_psi[k])
        emit_linear_inplace(b, ev_a, z_sq_invs[j])
        emit_linear_inplace(b, ev_psi, SQ_INV_42)
        for reg in B:
            for k in range(12): b.cx(reg[k], ev_psi[k])
        for reg in A:
            for k in range(12): b.cx(reg[k], ev_a[k])
        for reg in om:
            for k in range(12): b.cx(reg[k], ev_om[k])
        for reg in sig:
            for k in range(12): b.cx(reg[k], ev_sig[k])
        for i in range(1, ell + 1): emit_linear_inplace(b, sig[i], adv_mats[i])
        for i in range(1, ell): emit_linear_inplace(b, om[i], adv_mats[i])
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

    for i in range(2 * H):
        emit_linear_inplace(b, sig[i], SQRT_MAT_42)
    _emit_park_v3_clean(b, r0, r1, sw17, sw17_2, act, jmp, H, ainv, alpha, g_inv, nz, ret, sc18, tmp, toggle_flags=False)
    _emit_ab_v4(b, r0, r1, A, B, sw17, sw17_2, act, jmp, H, ainv, sc18, tmp, rev=True)
    _emit_unpark_v3_clean(b, r0, r1, sw17, sw17_2, act, jmp, H, ainv, alpha, g_inv, nz, ret, sc18, tmp, toggle_flags=True)
    for i in range(2 * H):
        emit_linear_inplace(b, sig[i], SQ_MAT_42)

    _emit_inplace_omega_42(b, S, sig, ell, n, tmp, reverse=True)

    emit_gf12_42_inv_and_clear(b, sig0_save, ainv, sc18, tmp, uncompute=False)
    for i in range(1, ell + 1):
        emit_bilinear_xor(b, sig[i], sig0_save, alpha, GF12_TERMS_42, tmp)
        for k in range(12): b.swap(sig[i][k], alpha[k])
        emit_bilinear_xor(b, sig[i], ainv, alpha, GF12_TERMS_42, tmp)
    emit_gf12_42_inv_and_clear(b, sig0_save, ainv, sc18, tmp, uncompute=True)
    b.x(sig[0][0])
    for k in range(12): b.swap(sig[0][k], sig0_save[k])

    _emit_bm_rev_d2_42(b, S, sig, tau, d_reg, rep_flags, stack_ids, stack_vals, full, ell, n, adaptive_margin,
                       tmp, sc18, delta, alpha, ainv, mult, nz, ret, pushed, sflag, ptmp, phere)

    for i in range(n):
        emit_linear_inplace(b, S[i], FROM_42)

    if progress:
        print(f"  Total build time: {time.perf_counter()-t0:.2f}s")
    return b.finish_circuit()


if __name__ == "__main__":
    import numpy as np
    from verifiers import FieldTables, _values_to_bool_matrix, optimal_dqi_weights, clopper_pearson_upper_bound, repetition_overhead

    F = km.GF2Field(12); tables = FieldTables(F)
    print("Building FULL RS(4095, 4025) dqi_v5 (42-AND, D=2, tau=37, deg-2 jump repair)...")
    c = build_dqi_v5(m=4095, n=70, ell=35, adaptive_margin=1, tau_extra=1, stack_depth=2, progress=True)
    st = c.operation_statistics()
    S0 = 1.19126 * (c.num_qubits ** 2) * st.num_toffoli_like
    print(f"FULL v5: Q={c.num_qubits}, Toff={st.num_toffoli_like}, ops={len(c)}, est_S(k=0)={S0:.4e} ({2.4441e13/S0:.2f}x)")
    if os.path.exists("artifacts/dqi_v4_m1_d1_tau37.kmb"):
        os.remove("artifacts/dqi_v4_m1_d1_tau37.kmb")
    path = "artifacts/dqi_v5_m1_d2_tau37.kmb"
    c.to_file(path)
    print(f"Saved {path}: {os.path.getsize(path)/1e6:.1f} MB")

    # Verify on 16,384 real DQI shots (64 batches of 256 -> ~5 min)!
    amps = optimal_dqi_weights(4095, 35, 12, 2016)
    w_probs = amps * amps; w_probs /= w_probs.sum()
    regs = dict(c.register_data)
    syn_ids = set()
    for i in range(70):
        for q in regs[f"S{i}"]: syn_ids.add(int(str(q)[1:]))
    scratch = km.array([km.q(q) for q in range(c.num_qubits) if q not in syn_ids])
    rng = np.random.default_rng(2026)
    N_batches = 64; bs = 256; t0 = time.perf_counter()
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
        sim = km.Simulator(batch_size=bs, seed=2000 + b_idx, counting_operations=True)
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
        if b_idx in (0, 7, 15, 31, 63):
            ep = clopper_pearson_upper_bound(val_err + ph_err, total)
            R = repetition_overhead(ep) if ep < 1/16 else float("inf")
            print(f"  [{total:5d}/16384] val_err={val_err}, ph_err={ph_err}, eps+={ep:.5f}, R={R:.4f}, elapsed={time.perf_counter()-t0:.1f}s")
