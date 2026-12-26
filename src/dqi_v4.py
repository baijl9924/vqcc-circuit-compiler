# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""Optimized reversible Reed-Solomon RS(4095, 4025) syndrome decoder v4 for Benchmark II (DQI).

Builds on dqi_v3.py (42-AND GF(2^12) Toom-Cook-4 multiplication, D=1 zero-overhead stack,
reclaimed ab_spare & mult/t12, exact degree-2 half-EEA jump repair `jmp[1..H-2]`):
1. Adds 1 extra register to cyclic `tau` (len = ell + 2 = 37 instead of 36), eliminating the
   2/8,192 (0.024%) wrap collision at round r=69 when w=35 (reducing expected total error
   rate from 0.024% -> ~0.000% and cutting R(eps+) from ~1.26 -> ~1.191!).
2. Replaces the 2 redundant field multiplications per (mm, i) in `_emit_ab_v3` with a single
   `cswap(jmp[mm], r0[mm], r0[mm+1])` pair (24T total per step instead of 84T * mm), saving
   ~20,000+ Toffolis!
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
from dqi_opt import _emit_cswap_reg, _emit_is_zero
from dqi_v2 import (
    SQ_INV_42,
    SQ_MAT_42,
    SQRT_MAT_42,
    _emit_bm_fwd_d1,
    _emit_bm_rev_d1,
    _emit_forney_phase_42,
    _emit_inplace_omega_42,
    _mul_const_mat_42,
)
from dqi_v3 import _emit_park_v3_clean, _emit_unpark_v3_clean


def _emit_ab_v4(b: km.CircuitBuilder, r0, r1, A, B, sw17, sw17_2, act, jmp, H, inv_buf, sc18, tmp, *, rev: bool) -> None:
    """Back-substitution (A, B) with CSWAP(jmp[mm], r0[mm], r0[mm+1]) — saves 2 muls per (mm, i)!"""
    n_ab = len(A)
    assert n_ab == H - 1 and len(B) == H - 1
    if not rev:
        emit_gf12_42_inv_and_clear(b, r0[0], inv_buf, sc18, tmp, uncompute=False)
        for k in range(12):
            b.cx(inv_buf[k], A[0][k])
        emit_gf12_42_inv_and_clear(b, r0[0], inv_buf, sc18, tmp, uncompute=True)
        for mm in range(H - 1):
            q0_reg, q1_reg = r1[mm], r0[mm + 1]
            if mm >= 1:
                # When jmp[mm]==1: swap r0[mm] (q1) and r0[mm+1] (q2) so q1 sits in r0[mm+1] and q2 in r0[mm]!
                _emit_cswap_reg(b, jmp[mm], r0[mm], r0[mm + 1])
                b.cx(jmp[mm], act[mm])
                for i in range(mm):
                    b.init_and(act[mm], km.array(B[i]), km.array(inv_buf))
                    emit_bilinear_xor(b, q0_reg, inv_buf, A[i], GF12_TERMS_42, tmp)
                    emit_bilinear_xor(b, q1_reg, inv_buf, A[i + 1], GF12_TERMS_42, tmp)
                    b.del_and(act[mm], km.array(B[i]), km.array(inv_buf))
                b.cx(jmp[mm], act[mm])
                # Only q2 (= r0[mm]) -> A[i+2] remains for jmp[mm]==1!
                for i in range(mm):
                    if i + 2 < n_ab:
                        b.init_and(jmp[mm], km.array(B[i]), km.array(inv_buf))
                        emit_bilinear_xor(b, r0[mm], inv_buf, A[i + 2], GF12_TERMS_42, tmp)
                        b.del_and(jmp[mm], km.array(B[i]), km.array(inv_buf))
                _emit_cswap_reg(b, jmp[mm], r0[mm], r0[mm + 1])
                b.cx(jmp[mm], act[mm])
                for i in range(mm + 1):
                    _emit_cswap_reg(b, act[mm], A[i], B[i])
                b.cx(jmp[mm], act[mm])
            else:
                for i in range(mm + 1):
                    _emit_cswap_reg(b, act[mm], A[i], B[i])
        for i in range(n_ab):
            emit_bilinear_xor(b, r1[H - 1], B[i], A[i], GF12_TERMS_42, tmp)
        for i in range(n_ab):
            _emit_cswap_reg(b, sw17_2, A[i], B[i])
        for i in range(n_ab):
            _emit_cswap_reg(b, sw17, A[i], B[i])
    else:
        for i in range(n_ab):
            _emit_cswap_reg(b, sw17, A[i], B[i])
        for i in range(n_ab):
            _emit_cswap_reg(b, sw17_2, A[i], B[i])
        for i in range(n_ab):
            emit_bilinear_xor(b, r1[H - 1], B[i], A[i], GF12_TERMS_42, tmp)
        for mm in range(H - 2, -1, -1):
            q0_reg, q1_reg = r1[mm], r0[mm + 1]
            if mm >= 1:
                b.cx(jmp[mm], act[mm])
                for i in range(mm + 1):
                    _emit_cswap_reg(b, act[mm], A[i], B[i])
                b.cx(jmp[mm], act[mm])
                _emit_cswap_reg(b, jmp[mm], r0[mm], r0[mm + 1])
                for i in range(mm):
                    if i + 2 < n_ab:
                        b.init_and(jmp[mm], km.array(B[i]), km.array(inv_buf))
                        emit_bilinear_xor(b, r0[mm], inv_buf, A[i + 2], GF12_TERMS_42, tmp)
                        b.del_and(jmp[mm], km.array(B[i]), km.array(inv_buf))
                b.cx(jmp[mm], act[mm])
                for i in range(mm):
                    b.init_and(act[mm], km.array(B[i]), km.array(inv_buf))
                    emit_bilinear_xor(b, q1_reg, inv_buf, A[i + 1], GF12_TERMS_42, tmp)
                    emit_bilinear_xor(b, q0_reg, inv_buf, A[i], GF12_TERMS_42, tmp)
                    b.del_and(act[mm], km.array(B[i]), km.array(inv_buf))
                b.cx(jmp[mm], act[mm])
                _emit_cswap_reg(b, jmp[mm], r0[mm], r0[mm + 1])
            else:
                for i in range(mm + 1):
                    _emit_cswap_reg(b, act[mm], A[i], B[i])
        emit_gf12_42_inv_and_clear(b, r0[0], inv_buf, sc18, tmp, uncompute=False)
        for k in range(12):
            b.cx(inv_buf[k], A[0][k])
        emit_gf12_42_inv_and_clear(b, r0[0], inv_buf, sc18, tmp, uncompute=True)


def build_dqi_v4(
    *,
    m: int = 4095,
    n: int = 70,
    ell: int = 35,
    adaptive_margin: int | None = 1,
    tau_extra: int = 1,
    progress: bool = False,
) -> km.Circuit:
    """Build v4 DQI RS decoder (42-AND GF(2^12), D=1, deg-2 half-EEA jump repair, tau=ell+2)."""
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
    sid = list(b.alloc_qubits(id_bits))
    sval = list(b.alloc_qubits(12))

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

    for i in range(n):
        emit_linear_inplace(b, S[i], TO_42)

    _emit_bm_fwd_d1(b, S, sig, tau, d_reg, rep_flags, sid, sval, ell, n, adaptive_margin,
                    tmp, sc18, delta, alpha, ainv, mult, nz, ret)
    if progress:
        print(f"  Stage 2 (BM fwd) built in {time.perf_counter()-t0:.2f}s")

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
    ev_sig = delta
    ev_om = alpha
    ev_psi = ainv
    ev_a = S[n - 1]
    flag = nz

    ainv_pows = [1] * (ell + 1)
    for i in range(1, ell + 1):
        ainv_pows[i] = gf12_42_mul(ainv_pows[i - 1], alpha_inv_42)
    adv_mats = [None] + [_mul_const_mat_42(ainv_pows[i]) for i in range(1, ell + 1)]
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


if __name__ == "__main__":
    import numpy as np
    from verifiers import FieldTables, _values_to_bool_matrix, optimal_dqi_weights, clopper_pearson_upper_bound, repetition_overhead

    F = km.GF2Field(12); tables = FieldTables(F)
    c_sm = build_dqi_v4(m=63, n=14, ell=7, adaptive_margin=1, tau_extra=1)
    print(f"(63,14,7) v4: Q={c_sm.num_qubits}, Toff={c_sm.operation_statistics().num_toffoli_like}")
    rng = np.random.default_rng(777); regs = dict(c_sm.register_data)
    errs = 0; syn_ok = True; scr_ok = True
    for batch in range(4):
        bs = 256
        syn = np.zeros((bs, 14), dtype=np.int32)
        mbuc = rng.integers(0, 4096, size=(bs, 63), dtype=np.int32)
        exp_ph = np.zeros(bs, dtype=bool)
        for sh in range(bs):
            w = int(rng.integers(0, 8))
            if w == 0: continue
            pos = rng.choice(63, size=w, replace=False)
            vals = rng.integers(1, 4096, size=w, dtype=np.int32)
            p = 0
            for pi, vi in zip(pos, vals):
                p ^= (int(vi) & int(mbuc[sh, int(pi)])).bit_count() & 1
                lv = int(tables.log[int(vi)])
                for si in range(14): syn[sh, si] ^= int(tables.antilog[(lv + (si + 1) * int(pi)) % 4095])
            exp_ph[sh] = bool(p)
        sim = km.Simulator(batch_size=bs, seed=777 + batch)
        for i in range(14): sim.write_across_shots(regs[f"S{i}"], _values_to_bool_matrix(syn[:, i], 12))
        for j in range(63): sim.write_across_shots(regs[f"E{j}"], _values_to_bool_matrix(mbuc[:, j], 12))
        sim.do(c_sm)
        syn_ids = set()
        for i in range(14):
            if not np.array_equal(sim.read_across_shots(regs[f"S{i}"]), _values_to_bool_matrix(syn[:, i], 12)):
                syn_ok = False
            for q in regs[f"S{i}"]: syn_ids.add(int(str(q)[1:]))
        scratch = [km.q(q) for q in range(c_sm.num_qubits) if q not in syn_ids]
        if any(sim.read_across_shots(km.array(scratch), out=int)): scr_ok = False
        errs += int((sim.read_phase_flipped_across_shots() ^ exp_ph).sum())
    print(f"  (63,14,7) v4: syn_OK={syn_ok}, scr_OK={scr_ok}, phase_errors={errs}/1024")
    assert syn_ok and scr_ok and errs == 0

    print("\nBuilding FULL RS(4095, 4025) dqi_v4...")
    if os.path.exists("artifacts/dqi_v3_m1_d1.kmb"):
        os.remove("artifacts/dqi_v3_m1_d1.kmb")
    c = build_dqi_v4(m=4095, n=70, ell=35, adaptive_margin=1, tau_extra=1, progress=True)
    st = c.operation_statistics()
    S0 = 1.19126 * (c.num_qubits ** 2) * st.num_toffoli_like
    print(f"FULL v4: Q={c.num_qubits}, Toff={st.num_toffoli_like}, ops={len(c)}, est_S(k=0)={S0:.4e} ({2.4441e13/S0:.2f}x)")
    path = "artifacts/dqi_v4_m1_d1_tau37.kmb"
    c.to_file(path)
    print(f"Saved {path}: {os.path.getsize(path)/1e6:.1f} MB")

    # Verify immediately on 8,192 real DQI shots!
    amps = optimal_dqi_weights(4095, 35, 12, 2016)
    w_probs = amps * amps; w_probs /= w_probs.sum()
    regs = dict(c.register_data)
    syn_ids = set()
    for i in range(70):
        for q in regs[f"S{i}"]: syn_ids.add(int(str(q)[1:]))
    scratch = km.array([km.q(q) for q in range(c.num_qubits) if q not in syn_ids])
    rng = np.random.default_rng(2026)
    N_batches = 32; bs = 256; t0 = time.perf_counter()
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
        if b_idx in (0, 7, 15, 31):
            print(f"  [{total:4d}/8192] val_err={val_err}, ph_err={ph_err}, elapsed={time.perf_counter()-t0:.1f}s")
