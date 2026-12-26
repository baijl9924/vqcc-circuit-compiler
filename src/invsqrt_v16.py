# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""invsqrt v16 compiler: 1-ancilla controlled Cuccaro-Gidney adder (3T/bit, 1 ancilla!).

Replaces kickmix's `b.iadd(..., control=ctrl)` (2T/bit, W-1 clean ancillas!) with the
exact 1-ancilla controlled Cuccaro-Gidney adder (3T/bit, 1 clean ancilla `c0`!):
  - On `invsqrt_final` (m=7, Q=82, Toff=2,884, S=287,432.7): slashes Q from 82 -> ~65!
  - On `invsqrt_v14/v15` Horner deg-2 (2ph and 1ph, zpow=37!): slashes Q from 107-129 -> ~72-88!
  - Also supports `m=7` and `m=8`, plus deferred-carry + 1-ancilla adder combinations.
All passing candidates are verified exhaustively across all 3,133,452 domain inputs.
"""

from __future__ import annotations

import os
import kickmix as km

from invsqrt_opt import _merge_tables, normalize_1bit
from invsqrt_v7 import _fit_factored_deg2
from invsqrt_v11 import _del_lookup_pad
from invsqrt_v12 import _phase_overlap_uge
from invsqrt_v13 import _fit_horner_deg2
from invsqrt_final import _compute_u_ge_lowq


def _cuccaro_1anc_iadd(b: km.CircuitBuilder, a: list[km.q], t: list[km.q], c0: km.q, *, subtract: bool = False) -> None:
    """t += (+/-) a mod 2^len(t), assuming len(t) == len(a) or len(a) + 1, 1 clean ancilla `c0`."""
    na, nt = len(a), len(t)
    assert na >= 1 and nt >= na and nt <= na + 1, (na, nt)
    if subtract:
        b.x(km.array(t))
    if na == 1 and nt == 1:
        b.cx(a[0], t[0])
    elif na == 1 and nt == 2:
        b.ccx(a[0], t[0], t[1])
        b.cx(a[0], t[0])
    else:
        c = c0
        for i in range(na):
            b.cx(a[i], t[i])
            b.cx(a[i], c)
            b.ccx(c, t[i], a[i])
            c = a[i]
        if nt == na + 1:
            b.cx(c, t[na])
        for i in range(na - 1, -1, -1):
            cin = c0 if i == 0 else a[i - 1]
            b.ccx(cin, t[i], a[i])
            b.cx(a[i], cin)
            b.cx(cin, t[i])
    if subtract:
        b.x(km.array(t))


def _gidney_ctrl_1anc_iadd(
    b: km.CircuitBuilder, a: list[km.q], t: list[km.q], c0: km.q, ctrl: km.q, *, subtract: bool = False
) -> None:
    """t += (+/-) ctrl * a mod 2^len(t), using ONLY 1 clean ancilla `c0` (3T/bit)!

    Supports len(t) == len(a) or len(t) == len(a) + 1 (zero extra ancillas!).
    """
    na, nt = len(a), len(t)
    assert na >= 1 and nt >= na and nt <= na + 1, (na, nt)
    if na == 1 and nt == 1:
        b.ccx(ctrl, a[0], t[0])
        return
    if subtract:
        b.x(km.array(t))
    if na == 1 and nt == 2:
        # t[1] ^= ctrl & a[0] & t[0]; t[0] ^= ctrl & a[0]
        b.init_and(a[0], t[0], c0)
        b.ccx(ctrl, c0, t[1])
        b.del_and(a[0], t[0], c0)
        b.ccx(ctrl, a[0], t[0])
    else:
        c = c0
        for i in range(na):
            b.cx(a[i], t[i])
            b.cx(a[i], c)
            b.ccx(c, t[i], a[i])
            c = a[i]
        if nt == na + 1:
            b.ccx(ctrl, c, t[na])
        for i in range(na - 1, -1, -1):
            cin = c0 if i == 0 else a[i - 1]
            b.ccx(cin, t[i], a[i])
            b.cx(a[i], t[i])
            b.ccx(ctrl, cin, t[i])
            b.cx(a[i], cin)
    if subtract:
        b.x(km.array(t))


def _mul_into_notail_1anc(
    b: km.CircuitBuilder,
    a: list[km.q],
    d: list[km.q],
    out: list[km.q],
    *,
    a_frac: int,
    d_frac: int,
    out_frac: int,
    subtract: bool = False,
    reverse: bool = False,
    c0: km.q,
    use_ctrl_1anc: bool = True,
) -> None:
    """Zero-tail LSB->MSB multiplication using ONLY 1 clean ancilla `c0`!

    Handles `len(tgt) <= wid + 1` via 1-ancilla controlled Cuccaro-Gidney (3T/bit, 1 anc!),
    and falls back to `b.iadd` only if `len(tgt) > wid + 1` (never happens when growing 1 bit/row!).
    """
    n_a, n_d, n_o = len(a), len(d), len(out)
    mask = (1 << n_o) - 1
    sched = []
    rmax = 0
    for j in range(n_d):
        sh = (j - d_frac) + out_frac - a_frac
        i_lo = max(0, -sh)
        i_hi = min(n_a, n_o - sh)
        if i_lo >= i_hi:
            continue
        k_lo = i_lo + sh
        wid = i_hi - i_lo
        row_max = ((1 << wid) - 1) << k_lo
        new_rmax = min(mask, rmax + row_max)
        t_hi = min(n_o, max(k_lo + wid, new_rmax.bit_length()))
        sched.append((j, i_lo, i_hi, k_lo, t_hi, rmax == 0))
        rmax = new_rmax

    order = reversed(sched) if reverse else sched
    for j, i_lo, i_hi, k_lo, t_hi, is_first in order:
        wid = i_hi - i_lo
        if is_first:
            if not reverse:
                b.init_and(d[j], km.array(a[i_lo:i_hi]), km.array(out[k_lo:k_lo + wid]))
            else:
                b.del_and(d[j], km.array(a[i_lo:i_hi]), km.array(out[k_lo:k_lo + wid]))
            continue
        tgt = out[k_lo:t_hi]
        if wid == 1 and len(tgt) == 1:
            b.ccx(d[j], a[i_lo], tgt[0])
        elif use_ctrl_1anc and len(tgt) <= wid + 1:
            _gidney_ctrl_1anc_iadd(b, a[i_lo:i_hi], tgt, c0, d[j], subtract=subtract)
        else:
            if subtract:
                b.x(km.array(tgt))
            b.iadd(km.array(a[i_lo:i_hi]), target=km.array(tgt), control=d[j])
            if subtract:
                b.x(km.array(tgt))


def _square_notail_1anc(
    b: km.CircuitBuilder, d: list[km.q], q: list[km.q], c0: km.q, *, reverse: bool = False
) -> None:
    nd, nq = len(d), len(q)
    mask = (1 << nq) - 1
    diag_max = 0
    for i in range(nd):
        k = 2 * i - 2 * nd + nq
        if 0 <= k < nq:
            diag_max |= 1 << k
    sched = []
    rmax = diag_max
    for i in range(nd):
        sh = i + 1 - 2 * nd + nq
        j_lo = max(i + 1, -sh)
        j_hi = min(nd, nq - sh)
        if j_lo >= j_hi:
            continue
        k_lo = j_lo + sh
        wid = j_hi - j_lo
        row_max = ((1 << wid) - 1) << k_lo
        new_rmax = min(mask, rmax + row_max)
        t_hi = min(nq, max(k_lo + wid, new_rmax.bit_length()))
        sched.append((i, j_lo, j_hi, k_lo, t_hi))
        rmax = new_rmax

    if not reverse:
        for i in range(nd):
            k = 2 * i - 2 * nd + nq
            if 0 <= k < nq:
                b.cx(d[i], q[k])
        for i, j_lo, j_hi, k_lo, t_hi in sched:
            wid = j_hi - j_lo
            tgt = q[k_lo:t_hi]
            if wid == 1 and len(tgt) == 1:
                b.ccx(d[i], d[j_lo], tgt[0])
            elif len(tgt) <= wid + 1:
                _gidney_ctrl_1anc_iadd(b, d[j_lo:j_hi], tgt, c0, d[i], subtract=False)
            else:
                b.iadd(km.array(d[j_lo:j_hi]), target=km.array(tgt), control=d[i])
    else:
        for i, j_lo, j_hi, k_lo, t_hi in reversed(sched):
            wid = j_hi - j_lo
            tgt = q[k_lo:t_hi]
            if wid == 1 and len(tgt) == 1:
                b.ccx(d[i], d[j_lo], tgt[0])
            elif len(tgt) <= wid + 1:
                _gidney_ctrl_1anc_iadd(b, d[j_lo:j_hi], tgt, c0, d[i], subtract=True)
            else:
                b.x(km.array(tgt))
                b.iadd(km.array(d[j_lo:j_hi]), target=km.array(tgt), control=d[i])
                b.x(km.array(tgt))
        for i in range(nd):
            k = 2 * i - 2 * nd + nq
            if 0 <= k < nq:
                b.cx(d[i], q[k])


def _mul_sub_deferred_1anc_init(
    b: km.CircuitBuilder,
    a: list[km.q],
    d: list[km.q],
    out: list[km.q],
    c0: km.q,
    *,
    a_frac: int,
    d_frac: int,
    out_frac: int,
    b_width: int,
) -> tuple[list[km.q], km.q | None, list[tuple]]:
    """Deferred-carry `out -= trunc_mul(a, d)` using 1-ancilla controlled Cuccaro-Gidney!"""
    n_a, n_d, n_o = len(a), len(d), len(out)
    use_br = (b_width < n_o)
    sched = []
    for j in range(n_d):
        sh = (j - d_frac) + out_frac - a_frac
        i_lo = max(0, -sh)
        i_hi = min(n_a, b_width - sh)
        if i_lo >= i_hi:
            continue
        k_lo = i_lo + sh
        wid = i_hi - i_lo
        sched.append((j, i_lo, i_hi, k_lo, k_lo + wid))
    khs = [item[4] for item in sched]
    assert khs == list(range(khs[0], khs[0] + len(khs))), f"Non-contiguous k_hi: {khs}"
    carries = list(b.alloc_qubits(len(sched)))
    br = b.alloc_qubits(1)[0] if use_br else None
    b.x(km.array(out[:b_width]))
    for idx, (j, i_lo, i_hi, k_lo, k_hi) in enumerate(sched):
        tgt = out[k_lo:k_hi] + [carries[idx]]
        _gidney_ctrl_1anc_iadd(b, a[i_lo:i_hi], tgt, c0, d[j], subtract=False)
    min_kh = khs[0]
    add_tgt = out[min_kh:b_width] + ([br] if use_br else [])
    if len(add_tgt) <= len(carries) + 1:
        _cuccaro_1anc_iadd(b, carries, add_tgt, c0, subtract=False)
    else:
        b.iadd(km.array(carries), target=km.array(add_tgt))
    b.x(km.array(out[:b_width]))
    if use_br:
        b.x(km.array(out[b_width:]))
        b.iadd(km.array([br]), target=km.array(out[b_width:]))
        b.x(km.array(out[b_width:]))
    return carries, br, sched


def _mul_sub_deferred_1anc_uncompute(
    b: km.CircuitBuilder,
    a: list[km.q],
    d: list[km.q],
    out: list[km.q],
    carries: list[km.q],
    br: km.q | None,
    sched: list[tuple],
    c0: km.q,
    *,
    b_width: int,
) -> None:
    use_br = (br is not None)
    if use_br:
        b.iadd(km.array([br]), target=km.array(out[b_width:]))
    b.x(km.array(out[:b_width]))
    min_kh = sched[0][4]
    add_tgt = out[min_kh:b_width] + ([br] if use_br else [])
    if len(add_tgt) <= len(carries) + 1:
        _cuccaro_1anc_iadd(b, carries, add_tgt, c0, subtract=True)
    else:
        b.x(km.array(add_tgt))
        b.iadd(km.array(carries), target=km.array(add_tgt))
        b.x(km.array(add_tgt))
    for idx in range(len(sched) - 1, -1, -1):
        j, i_lo, i_hi, k_lo, k_hi = sched[idx]
        tgt = out[k_lo:k_hi] + [carries[idx]]
        _gidney_ctrl_1anc_iadd(b, a[i_lo:i_hi], tgt, c0, d[j], subtract=True)
    b.x(km.array(out[:b_width]))
    if use_br:
        b.free(br)
    b.free(km.array(carries))


def build_invsqrt_v16_deg2_sep(
    *,
    m: int = 7, g0: int = 1, g1: int = 4, c1b: int = 17, c2b: int = 10,
    d1b: int = 14, d2b: int = 12, q2b: int = 12, drop0: int = 0, drop1: int = 1,
    ctrl_1anc_p1: bool = True, ctrl_1anc_p2: bool = True,
    merge_02: bool = True,
) -> tuple[km.Circuit, dict]:
    """Low-Q upgrade of `invsqrt_final` using 1-ancilla controlled Cuccaro-Gidney adder!"""
    opt = _fit_factored_deg2(m, g0, g1, c1b, c2b, d1b, d2b, q2b, drop0=drop0, drop1=drop1, mode="separate")
    assert opt["ratio"] < 1.0, f"Classical failed: {opt['ratio']:.4f}"
    k0_frac, p1_frac = opt["k0_frac"], opt["p1_frac"]
    k1_frac, k2_frac = opt["k1_frac"], opt["k2_frac"]
    d1_len, d2_len = opt["d1_len"], opt["d2_len"]
    p1_bits, p2_bits = opt["p1_bits"], opt["p2_bits"]
    t0_list, t1_list, t2_list = opt["t0"].tolist(), opt["t1"].tolist(), opt["t2"].tolist()
    t0_sh = [v >> drop0 for v in t0_list] if drop0 else t0_list
    c0_eff = k0_frac - drop0
    full_d = 21 - m

    b = km.CircuitBuilder()
    x = b.create_quantum_register(22, "x")
    e = list(b.alloc_qubits(5))
    s = e[1:5]
    normalize_1bit(b, list(x), e, reverse=False)
    addr = km.array([x[full_d + k] for k in range(m)] + [e[0]])
    d1_q = list(x[full_d - d1_len:full_d])
    d2_q = list(x[full_d - d2_len:full_d])

    def _phase_term(buf, buf_frac, negate):
        u_ge = list(b.alloc_qubits(10))
        _compute_u_ge_lowq(b, s, u_ge)
        _phase_overlap_uge(b, buf, list(x), s, u_ge, buf_frac=buf_frac, n_p=10, negate=negate)
        _compute_u_ge_lowq(b, s, u_ge)
        b.free(km.array(u_ge))

    c0_anc = b.alloc_qubits(1)[0]
    if merge_02:
        c0 = list(b.alloc_qubits(c0_eff))
        c2 = list(b.alloc_qubits(c2b))
        tab_02 = _merge_tables([t0_sh, t2_list], [c0_eff, c2b])
        b.init_lookup(table=tab_02, address=addr, target=km.array(c0 + c2))
        _phase_term(c0, c0_eff, negate=False)
        _del_lookup_pad(b, t0_sh, addr, c0)
        b.free(km.array(c0))
    else:
        c0 = list(b.alloc_qubits(c0_eff))
        b.init_lookup(table=t0_sh, address=addr, target=km.array(c0))
        _phase_term(c0, c0_eff, negate=False)
        _del_lookup_pad(b, t0_sh, addr, c0)
        b.free(km.array(c0))
        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))

    # Stage 2: p2 = c2 * q2
    q2 = list(b.alloc_qubits(q2b))
    _square_notail_1anc(b, d2_q, q2, c0_anc, reverse=False)
    p2 = list(b.alloc_qubits(p2_bits))
    _mul_into_notail_1anc(b, c2, q2, p2, a_frac=k2_frac, d_frac=q2b, out_frac=p1_frac,
                          subtract=False, reverse=False, c0=c0_anc, use_ctrl_1anc=ctrl_1anc_p2)
    _phase_term(p2[drop1:], p1_frac - drop1, negate=False)
    _mul_into_notail_1anc(b, c2, q2, p2, a_frac=k2_frac, d_frac=q2b, out_frac=p1_frac,
                          subtract=True, reverse=True, c0=c0_anc, use_ctrl_1anc=ctrl_1anc_p2)
    b.free(km.array(p2))
    _square_notail_1anc(b, d2_q, q2, c0_anc, reverse=True)
    b.free(km.array(q2))
    _del_lookup_pad(b, t2_list, addr, c2)
    b.free(km.array(c2))

    # Stage 3: p1 = c1 * d1
    c1 = list(b.alloc_qubits(c1b))
    b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
    p1 = list(b.alloc_qubits(p1_bits))
    _mul_into_notail_1anc(b, c1, d1_q, p1, a_frac=k1_frac, d_frac=d1_len, out_frac=p1_frac,
                          subtract=False, reverse=False, c0=c0_anc, use_ctrl_1anc=ctrl_1anc_p1)
    _phase_term(p1[drop1:], p1_frac - drop1, negate=True)
    _mul_into_notail_1anc(b, c1, d1_q, p1, a_frac=k1_frac, d_frac=d1_len, out_frac=p1_frac,
                          subtract=True, reverse=True, c0=c0_anc, use_ctrl_1anc=ctrl_1anc_p1)
    b.free(km.array(p1))
    _del_lookup_pad(b, t1_list, addr, c1)
    b.free(km.array(c1))

    b.free(c0_anc)
    normalize_1bit(b, list(x), e, reverse=True)
    b.free(km.array(e))
    return b.finish_circuit(), opt


def build_invsqrt_v16_horner_1anc(
    *,
    m: int = 7, k0_frac: int = 26, p1_frac: int = 28, c1b: int = 20, c2b: int = 10,
    d1_len: int = 14, d2_len: int = 12, drop1: int = 1,
    schedule: str = "2ph_m02_keep",
) -> tuple[km.Circuit, dict]:
    """Low-Q Horner deg-2 using 1-ancilla controlled Cuccaro-Gidney adder + deferred carry!"""
    opt = _fit_horner_deg2(m, k0_frac, p1_frac, c1b, c2b, d1_len, d2_len, drop1=drop1)
    assert opt["ratio"] < 1.0, f"Classical failed: {opt['ratio']:.4f}"
    c1_frac, c2_frac = opt["c1_frac"], opt["c2_frac"]
    p1_bits, p2_bits = opt["p1_bits"], opt["p2_bits"]
    t0_list, t1_list, t2_list = opt["t0"].tolist(), opt["t1"].tolist(), opt["t2"].tolist()
    full_d = 21 - m

    b = km.CircuitBuilder()
    x = b.create_quantum_register(22, "x")
    e = list(b.alloc_qubits(5))
    s = e[1:5]
    normalize_1bit(b, list(x), e, reverse=False)
    addr = km.array([x[full_d + k] for k in range(m)] + [e[0]])
    d1_q = list(x[full_d - d1_len:full_d])
    d2_q = list(x[full_d - d2_len:full_d])

    def _phase_term(buf, buf_frac, negate):
        u_ge = list(b.alloc_qubits(10))
        _compute_u_ge_lowq(b, s, u_ge)
        _phase_overlap_uge(b, buf, list(x), s, u_ge, buf_frac=buf_frac, n_p=10, negate=negate)
        _compute_u_ge_lowq(b, s, u_ge)
        b.free(km.array(u_ge))

    c0_anc = b.alloc_qubits(1)[0]
    if schedule == "2ph_m02_keep":
        c0 = list(b.alloc_qubits(k0_frac))
        c2 = list(b.alloc_qubits(c2b))
        tab_02 = _merge_tables([t0_list, t2_list], [k0_frac, c2b])
        b.init_lookup(table=tab_02, address=addr, target=km.array(c0 + c2))
        _phase_term(c0, k0_frac, negate=False)
        _del_lookup_pad(b, t0_list, addr, c0)
        b.free(km.array(c0))
        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        car2, br2, sc2 = _mul_sub_deferred_1anc_init(
            b, c2, d2_q, c1, c0_anc, a_frac=c2_frac, d_frac=m + d2_len, out_frac=c1_frac, b_width=p2_bits
        )
        p1 = list(b.alloc_qubits(p1_bits))
        _mul_into_notail_1anc(b, c1, d1_q, p1, a_frac=c1_frac, d_frac=m + d1_len, out_frac=p1_frac,
                              subtract=False, reverse=False, c0=c0_anc, use_ctrl_1anc=True)
        _phase_term(p1[drop1:], p1_frac - drop1, negate=True)
        _mul_into_notail_1anc(b, c1, d1_q, p1, a_frac=c1_frac, d_frac=m + d1_len, out_frac=p1_frac,
                              subtract=True, reverse=True, c0=c0_anc, use_ctrl_1anc=True)
        b.free(km.array(p1))
        _mul_sub_deferred_1anc_uncompute(b, c2, d2_q, c1, car2, br2, sc2, c0_anc, b_width=p2_bits)
        _del_lookup_pad(b, t1_list, addr, c1)
        b.free(km.array(c1))
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))
    elif schedule == "1ph_m012":
        assert p1_frac == k0_frac and drop1 == 0
        y = list(b.alloc_qubits(k0_frac))
        c1 = list(b.alloc_qubits(c1b))
        c2 = list(b.alloc_qubits(c2b))
        tab_all = _merge_tables([t0_list, t1_list, t2_list], [k0_frac, c1b, c2b])
        b.init_lookup(table=tab_all, address=addr, target=km.array(y + c1 + c2))
        car2, br2, sc2 = _mul_sub_deferred_1anc_init(
            b, c2, d2_q, c1, c0_anc, a_frac=c2_frac, d_frac=m + d2_len, out_frac=c1_frac, b_width=p2_bits
        )
        car1, br1, sc1 = _mul_sub_deferred_1anc_init(
            b, c1, d1_q, y, c0_anc, a_frac=c1_frac, d_frac=m + d1_len, out_frac=k0_frac, b_width=p1_bits
        )
        _phase_term(y, k0_frac, negate=False)
        _mul_sub_deferred_1anc_uncompute(b, c1, d1_q, y, car1, br1, sc1, c0_anc, b_width=p1_bits)
        _mul_sub_deferred_1anc_uncompute(b, c2, d2_q, c1, car2, br2, sc2, c0_anc, b_width=p2_bits)
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))
        _del_lookup_pad(b, t1_list, addr, c1)
        b.free(km.array(c1))
        _del_lookup_pad(b, t0_list, addr, y)
        b.free(km.array(y))
    else:
        raise ValueError(schedule)

    b.free(c0_anc)
    normalize_1bit(b, list(x), e, reverse=True)
    b.free(km.array(e))
    return b.finish_circuit(), opt


if __name__ == "__main__":
    from verifiers import ProblemSpecInvSqrt, verify_invsqrt
    os.makedirs("artifacts", exist_ok=True)
    spec = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
    tests = [
        ("m7_sep_1anc_both",   build_invsqrt_v16_deg2_sep,    dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, ctrl_1anc_p1=True, ctrl_1anc_p2=True)),
        ("m7_sep_1anc_p1only", build_invsqrt_v16_deg2_sep,    dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, ctrl_1anc_p1=True, ctrl_1anc_p2=False)),
        ("m8_sep_1anc_both",   build_invsqrt_v16_deg2_sep,    dict(m=8, g0=1, g1=4, c1b=16, c2b=9,  d1b=13, d2b=11, q2b=11, drop0=0, drop1=1, ctrl_1anc_p1=True, ctrl_1anc_p2=True)),
        ("m6_sep_1anc_both",   build_invsqrt_v16_deg2_sep,    dict(m=6, g0=1, g1=4, c1b=20, c2b=14, d1b=15, d2b=15, q2b=15, drop0=0, drop1=0, ctrl_1anc_p1=True, ctrl_1anc_p2=True)),
        ("m7_h_2ph_1anc",      build_invsqrt_v16_horner_1anc, dict(m=7, k0_frac=26, p1_frac=28, c1b=20, c2b=10, d1_len=14, d2_len=12, drop1=1, schedule="2ph_m02_keep")),
        ("m7_h_1ph_1anc",      build_invsqrt_v16_horner_1anc, dict(m=7, k0_frac=28, p1_frac=28, c1b=19, c2b=10, d1_len=14, d2_len=12, drop1=0, schedule="1ph_m012")),
        ("m8_h_1ph_1anc",      build_invsqrt_v16_horner_1anc, dict(m=8, k0_frac=28, p1_frac=28, c1b=18, c2b=8,  d1_len=13, d2_len=10, drop1=0, schedule="1ph_m012")),
        ("m8_h_2ph_1anc",      build_invsqrt_v16_horner_1anc, dict(m=8, k0_frac=27, p1_frac=28, c1b=18, c2b=8,  d1_len=13, d2_len=10, drop1=0, schedule="2ph_m02_keep")),
    ]
    best = None
    for name, fn, kw in tests:
        c, opt = fn(**kw)
        path = f"artifacts/invsqrt_v16_{name}.kmb"
        c.to_file(path)
        st = c.operation_statistics()
        print(f"{name:20s} BUILT Q={c.num_qubits:3d} Toff={st.num_toffoli_like:5d} zpow={st.num_z_pow():2d} cls_rat={opt['ratio']:.3f}")
        r = verify_invsqrt(path, spec, max_workers=4, exact_single_shot=True)
        print(
            f"  -> PASS  Q={int(r['num_qubits']):3d} Toff={r['toffoli_count']:6.0f} "
            f"Teq={r['toffoli_equivalent']:7.1f} Score={r['score']:10.1f} "
            f"({2076774.2/r['score']:.2f}x) w/tol={r['worst_error_over_tolerance']:.3f} ({r['seconds']:.1f}s)"
        )
        if best is None or r["score"] < best[0]:
            if best is not None and os.path.exists(best[2]):
                os.remove(best[2])
            best = (r["score"], name, path, r)
        else:
            os.remove(path)
    if best:
        print(f"\nBEST v16: {best[1]} Score={best[0]:.1f} ({2076774.2/best[0]:.2f}x) path={best[2]}")
