# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""invsqrt v20 compiler:
  1. Reclaims guaranteed-|1> x[21] after normalize_1bit as a free clean ancilla
     (b.x(x[21]) before/after), eliminating c0_anc (-1q at 0T -> Q=71 on v19!).
  2. Adds 1-phase in-place y = c0 + c2*d2^2 - c1*d1 (no q2, no p1, no p2, single
     phase_overlap saving ~704 Teq vs 3-phase v19!) with hybrid q_cap adder and
     direct q2-free c2*d2^2 accumulation (diagonal + cross terms).
  3. Exhaustively verifies every candidate on all 3,133,452 inputs with kickmix.
"""

from __future__ import annotations

import math
import os
import kickmix as km
import numpy as np

from invsqrt_opt import _cheb_uncentered, _merge_tables, normalize_1bit
from invsqrt_v7 import _fit_factored_deg2
from invsqrt_v11 import _del_lookup_pad
from invsqrt_v16 import _gidney_ctrl_1anc_iadd
from invsqrt_v19 import _mul_into_notail_qcap, _phase_overlap_nouge_opt, _square_notail_qcap


def _add_row_qcap(
    b: km.CircuitBuilder,
    ctrl: km.q,
    row_a: list[km.q],
    tgt: list[km.q],
    c0: km.q,
    *,
    q_cap: int,
    subtract: bool,
) -> None:
    """In-place tgt += (+/-) ctrl * row_a (mod 2^len(tgt)), adaptive Gidney/1-anc."""
    wid = len(row_a)
    nt = len(tgt)
    if wid == 0 or nt == 0:
        return
    if wid == 1 and nt == 1:
        b.ccx(ctrl, row_a[0], tgt[0])
        return
    live = b.num_allocated_qubits
    need_ga = wid + max(0, nt - 1)
    need_gc = max(0, nt - 1)
    if live + need_ga + 1 <= q_cap and wid >= 2:
        s_tmp = list(b.alloc_qubits(wid))
        b.init_and(ctrl, km.array(row_a), km.array(s_tmp))
        if subtract:
            b.x(km.array(tgt))
        b.iadd(km.array(s_tmp), target=km.array(tgt))
        if subtract:
            b.x(km.array(tgt))
        b.del_and(ctrl, km.array(row_a), km.array(s_tmp))
        b.free(km.array(s_tmp))
    elif live + need_gc + 1 <= q_cap:
        if subtract:
            b.x(km.array(tgt))
        b.iadd(km.array(row_a), target=km.array(tgt), control=ctrl)
        if subtract:
            b.x(km.array(tgt))
    elif nt <= wid + 1:
        _gidney_ctrl_1anc_iadd(b, row_a, tgt, c0, ctrl, subtract=subtract)
    else:
        if subtract:
            b.x(km.array(tgt))
        b.iadd(km.array(row_a), target=km.array(tgt), control=ctrl)
        if subtract:
            b.x(km.array(tgt))


def _mul_inplace_qcap(
    b: km.CircuitBuilder,
    a: list[km.q],
    d: list[km.q],
    y: list[km.q],
    c0: km.q,
    *,
    a_frac: int,
    d_frac: int,
    y_frac: int,
    q_cap: int,
    subtract: bool,
    reverse: bool = False,
) -> None:
    """In-place y += (+/-) trunc(a * d) mod 2^len(y) using LSB->MSB (or reversed)."""
    n_a, n_d, n_y = len(a), len(d), len(y)
    sched = []
    for j in range(n_d):
        sh = (j - d_frac) + y_frac - a_frac
        i_lo = max(0, -sh)
        i_hi = min(n_a, n_y - sh)
        if i_lo >= i_hi:
            continue
        k_lo = i_lo + sh
        sched.append((j, i_lo, i_hi, k_lo))
    order = reversed(sched) if reverse else sched
    for j, i_lo, i_hi, k_lo in order:
        _add_row_qcap(b, d[j], a[i_lo:i_hi], y[k_lo:n_y], c0, q_cap=q_cap, subtract=subtract)


def _mul_inplace_upper_qcap(
    b: km.CircuitBuilder,
    a: list[km.q],
    d: list[km.q],
    y: list[km.q],
    c0: km.q,
    *,
    a_frac: int,
    d_frac: int,
    y_frac: int,
    w_cap: int,
    q_cap: int,
    subtract: bool,
    reverse: bool = False,
) -> None:
    """In-place y[:w_cap] += (+/-) trunc(a*d) with carry ripple ONLY up to w_cap (since p2/p1 bounded!)."""
    n_a, n_d, n_y = len(a), len(d), len(y)
    top = min(n_y, w_cap)
    sched = []
    for j in range(n_d):
        sh = (j - d_frac) + y_frac - a_frac
        i_lo = max(0, -sh)
        i_hi = min(n_a, top - sh)
        if i_lo >= i_hi:
            continue
        k_lo = i_lo + sh
        sched.append((j, i_lo, i_hi, k_lo))
    order = reversed(sched) if reverse else sched
    for j, i_lo, i_hi, k_lo in order:
        # Note: a carry out of top-1 can still propagate into y[top:n_y], so ripple to n_y!
        _add_row_qcap(b, d[j], a[i_lo:i_hi], y[k_lo:n_y], c0, q_cap=q_cap, subtract=subtract)


def _add_c2_d2sq_noq2_qcap(
    b: km.CircuitBuilder,
    c2: list[km.q],
    d2: list[km.q],
    y: list[km.q],
    c0: km.q,
    *,
    c2_frac: int,
    d2_len: int,
    y_frac: int,
    q_cap: int,
    subtract: bool,
    reverse: bool = False,
) -> None:
    """In-place y += (+/-) c2 * d2^2 WITHOUT allocating q2 (0 extra regs!).

    Uses d2^2 = sum_i d2[i] * 2^(2i) + 2 * sum_{i<j} d2[i]*d2[j] * 2^(i+j),
    where d2 represents sum_i d2[i] * 2^(i - d2_len) (so 2^(i+j - 2*d2_len) scaling!).
    Each cross term (i < j) computes tmp = d2[i] & d2[j] into a single clean ancilla `and_q`
    (Wait: cannot reuse c0 if _gidney_ctrl_1anc_iadd uses c0 -> allocate 1q `and_q` ONLY when needed!).
    """
    n_c2, n_y = len(c2), len(y)
    # Build exact list of (i, j, i_lo, i_hi, k_lo) where i <= j; i==j is diagonal, i<j has extra +1 shift!
    terms = []
    for i in range(d2_len):
        for j in range(i, d2_len):
            sq_exp = (2 * i - 2 * d2_len) if i == j else (i + j + 1 - 2 * d2_len)
            sh = sq_exp + y_frac - c2_frac
            i_lo = max(0, -sh)
            i_hi = min(n_c2, n_y - sh)
            if i_lo >= i_hi:
                continue
            k_lo = i_lo + sh
            terms.append((i, j, i_lo, i_hi, k_lo))
    order = reversed(terms) if reverse else terms
    and_q = b.alloc_qubits(1)[0]
    for i, j, i_lo, i_hi, k_lo in order:
        if i == j:
            _add_row_qcap(b, d2[i], c2[i_lo:i_hi], y[k_lo:n_y], c0, q_cap=q_cap, subtract=subtract)
        else:
            b.init_and(d2[i], d2[j], and_q)
            _add_row_qcap(b, and_q, c2[i_lo:i_hi], y[k_lo:n_y], c0, q_cap=q_cap, subtract=subtract)
            b.del_and(d2[i], d2[j], and_q)
    b.free(and_q)


def _classical_fit_1ph(m: int, y_frac: int, c1b: int, c2b: int, d1b: int, d2b: int):
    """Exact classical simulation of y = t0 - trunc(c1*d1) + trunc(c2*d2^2) at y_frac bits!"""
    n_addr = 1 << (m + 1)
    raw = []
    for idx in range(n_addr):
        is0 = (idx >> m) & 1
        sub = idx & ((1 << m) - 1)
        a = 1.0 + sub * (2.0 ** (-m))
        cs = _cheb_uncentered(2, a, a + 2.0 ** (-m))
        if is0 == 0:
            cs = cs / math.sqrt(2.0)
        raw.append(cs)

    k1_max = max((-cs[1]) * (2.0 ** (-m)) for cs in raw)
    k1_int = math.ceil(math.log2(k1_max * 1.01))
    k1_frac = c1b - k1_int
    k2_max = max(cs[2] * (2.0 ** (-2 * m)) for cs in raw)
    k2_int = math.ceil(math.log2(k2_max * 1.01))
    k2_frac = c2b - k2_int

    t0 = np.array([min((1 << y_frac) - 1, int(round(cs[0] * (1 << y_frac)))) for cs in raw], dtype=np.int64)
    t1 = np.array([min((1 << c1b) - 1, int(round((-cs[1]) * (1 << (k1_frac - m))))) for cs in raw], dtype=np.int64)
    t2 = np.array([min((1 << c2b) - 1, int(round(cs[2] * (1 << (k2_frac - 2 * m))))) for cs in raw], dtype=np.int64)

    max_x = 3 * ((1 << 10) - 2) ** 2
    xs = np.arange(1, max_x + 1, dtype=np.uint32)
    _, exp = np.frexp(xs.astype(np.float64))
    e = (22 - exp).astype(np.int32)
    e0 = e & 1
    s = e >> 1
    x_norm = xs << e
    sub = (x_norm >> (21 - m)) & ((1 << m) - 1)
    idx_all = sub | (e0 << m)
    full_d = 21 - m
    d1_len = min(d1b, full_d)
    d2_len = min(d2b, full_d)
    d1 = (x_norm >> (full_d - d1_len)) & ((1 << d1_len) - 1)
    d2 = (x_norm >> (full_d - d2_len)) & ((1 << d2_len) - 1)

    # Exact row-by-row accumulation matching circuit bit-for-bit!
    mask = (1 << y_frac) - 1
    y = t0[idx_all].copy()
    c2_all = t2[idx_all]
    for i in range(d2_len):
        bi = (d2 >> i) & 1
        for j in range(i, d2_len):
            sq_exp = (2 * i - 2 * d2_len) if i == j else (i + j + 1 - 2 * d2_len)
            sh = sq_exp + y_frac - k2_frac
            i_lo = max(0, -sh)
            i_hi = min(c2b, y_frac - sh)
            if i_lo >= i_hi:
                continue
            k_lo = i_lo + sh
            row = ((c2_all >> i_lo) & ((1 << (i_hi - i_lo)) - 1)) << k_lo
            ctl = bi if i == j else (bi & ((d2 >> j) & 1))
            y = (y + ctl * row) & mask

    c1_all = t1[idx_all]
    for j in range(d1_len):
        sh = (j - d1_len) + y_frac - k1_frac
        i_lo = max(0, -sh)
        i_hi = min(c1b, y_frac - sh)
        if i_lo >= i_hi:
            continue
        k_lo = i_lo + sh
        row = ((c1_all >> i_lo) & ((1 << (i_hi - i_lo)) - 1)) << k_lo
        ctl = (d1 >> j) & 1
        y = (y - ctl * row) & mask

    # Exact comparison against target/tol in units of 2^-64 turns (beta=1, n_p=10, prec=24)
    # Wait: phase_overlap shifts y by s - 10, so value in turns = y * 2^(s - 10 - y_frac)
    f_val = y.astype(np.float64) * np.ldexp(1.0, s - 10 - y_frac)
    tgt = 1.0 / np.sqrt(xs.astype(np.float64))
    tol = np.ldexp(tgt, -24)
    ratio = float(np.max(np.abs(f_val - tgt) / tol))
    return dict(
        ratio=ratio, y_frac=y_frac, k1_frac=k1_frac, k2_frac=k2_frac,
        d1_len=d1_len, d2_len=d2_len, t0=t0, t1=t1, t2=t2,
    )


def build_invsqrt_v20_sep_x21(
    *,
    m: int = 7, g0: int = 1, g1: int = 4, c1b: int = 17, c2b: int = 10,
    d1b: int = 14, d2b: int = 12, q2b: int = 12, drop0: int = 0, drop1: int = 1,
    q_cap: int = 71,
) -> tuple[km.Circuit, dict]:
    """v19 winning architecture + x[21]==1 reclaimed as free clean c0_anc (-1q at 0T!)."""
    opt = _fit_factored_deg2(m, g0, g1, c1b, c2b, d1b, d2b, q2b, drop0=drop0, drop1=drop1, mode="separate")
    assert opt["ratio"] < 1.0, f"Classical failed: {opt['ratio']:.4f}"
    k0_frac, p1_frac = opt["k0_frac"], opt["p1_frac"]
    k1_frac, k2_frac = opt["k1_frac"], opt["k2_frac"]
    d1_len, d2_len = opt["d1_len"], opt["d2_len"]
    p1_bits, p2_bits = opt["p1_bits"], opt["p2_bits"]
    t0_list, t1_list, t2_list = opt["t0"].tolist(), opt["t1"].tolist(), opt["t2"].tolist()
    full_d = 21 - m

    b = km.CircuitBuilder()
    x = b.create_quantum_register(22, "x")
    e = list(b.alloc_qubits(5))
    s = e[1:5]
    normalize_1bit(b, list(x), e, reverse=False)
    # After normalize_1bit, x[21] is unconditionally |1> for all x >= 1!
    # Flip x[21] -> |0> and reuse it as the clean 1-ancilla `c0_anc` (-1q at 0T!).
    # Note: phase_overlap only reads x_norm[:10], addr only reads x[full_d:21] and e[0]!
    c0_anc = x[21]
    b.x(c0_anc)

    addr = km.array([x[full_d + k] for k in range(m)] + [e[0]])
    d1_q = list(x[full_d - d1_len:full_d])
    d2_q = list(x[full_d - d2_len:full_d])

    c0 = list(b.alloc_qubits(k0_frac))
    c2 = list(b.alloc_qubits(c2b))
    tab_02 = _merge_tables([t0_list, t2_list], [k0_frac, c2b])
    b.init_lookup(table=tab_02, address=addr, target=km.array(c0 + c2))
    _phase_overlap_nouge_opt(b, c0, list(x), s, buf_frac=k0_frac, n_p=10, negate=False)
    _del_lookup_pad(b, t0_list, addr, c0)
    b.free(km.array(c0))

    q2 = list(b.alloc_qubits(q2b))
    _square_notail_qcap(b, d2_q, q2, c0_anc, q_cap=q_cap, reverse=False)
    p2 = list(b.alloc_qubits(p2_bits))
    _mul_into_notail_qcap(b, c2, q2, p2, c0_anc, a_frac=k2_frac, d_frac=q2b, out_frac=p1_frac, q_cap=q_cap)
    _phase_overlap_nouge_opt(b, p2[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=False)
    _mul_into_notail_qcap(b, c2, q2, p2, c0_anc, a_frac=k2_frac, d_frac=q2b, out_frac=p1_frac, q_cap=q_cap, subtract=True, reverse=True)
    b.free(km.array(p2))
    _square_notail_qcap(b, d2_q, q2, c0_anc, q_cap=q_cap, reverse=True)
    b.free(km.array(q2))
    _del_lookup_pad(b, t2_list, addr, c2)
    b.free(km.array(c2))

    c1 = list(b.alloc_qubits(c1b))
    b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
    p1 = list(b.alloc_qubits(p1_bits))
    _mul_into_notail_qcap(b, c1, d1_q, p1, c0_anc, a_frac=k1_frac, d_frac=d1_len, out_frac=p1_frac, q_cap=q_cap)
    _phase_overlap_nouge_opt(b, p1[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=True)
    _mul_into_notail_qcap(b, c1, d1_q, p1, c0_anc, a_frac=k1_frac, d_frac=d1_len, out_frac=p1_frac, q_cap=q_cap, subtract=True, reverse=True)
    b.free(km.array(p1))
    _del_lookup_pad(b, t1_list, addr, c1)
    b.free(km.array(c1))

    b.x(c0_anc)
    normalize_1bit(b, list(x), e, reverse=True)
    b.free(km.array(e))
    return b.finish_circuit(), opt


def build_invsqrt_v20_1ph(
    *,
    m: int = 7, y_frac: int = 27, c1b: int = 17, c2b: int = 10, d1b: int = 14, d2b: int = 12,
    q_cap: int = 76,
    keep_c2: bool = False,
) -> tuple[km.Circuit, dict]:
    """1-phase in-place y = c0 + c2*d2^2 - c1*d1 (no q2, no p1, no p2, single phase_overlap!)."""
    opt = _classical_fit_1ph(m, y_frac, c1b, c2b, d1b, d2b)
    assert opt["ratio"] < 1.0, f"Classical 1ph failed: {opt['ratio']:.4f}"
    k1_frac, k2_frac = opt["k1_frac"], opt["k2_frac"]
    d1_len, d2_len = opt["d1_len"], opt["d2_len"]
    t0_list, t1_list, t2_list = opt["t0"].tolist(), opt["t1"].tolist(), opt["t2"].tolist()
    full_d = 21 - m

    b = km.CircuitBuilder()
    x = b.create_quantum_register(22, "x")
    e = list(b.alloc_qubits(5))
    s = e[1:5]
    normalize_1bit(b, list(x), e, reverse=False)
    c0_anc = x[21]
    b.x(c0_anc)

    addr = km.array([x[full_d + k] for k in range(m)] + [e[0]])
    d1_q = list(x[full_d - d1_len:full_d])
    d2_q = list(x[full_d - d2_len:full_d])

    y = list(b.alloc_qubits(y_frac))
    c2 = list(b.alloc_qubits(c2b))
    tab_02 = _merge_tables([t0_list, t2_list], [y_frac, c2b])
    b.init_lookup(table=tab_02, address=addr, target=km.array(y + c2))
    _add_c2_d2sq_noq2_qcap(b, c2, d2_q, y, c0_anc, c2_frac=k2_frac, d2_len=d2_len, y_frac=y_frac, q_cap=q_cap, subtract=False, reverse=False)
    if not keep_c2:
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))

    c1 = list(b.alloc_qubits(c1b))
    b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
    _mul_inplace_qcap(b, c1, d1_q, y, c0_anc, a_frac=k1_frac, d_frac=d1_len, y_frac=y_frac, q_cap=q_cap, subtract=True, reverse=False)

    # Single phase_overlap on y! (Saves ~704 Teq vs 3-phase!)
    _phase_overlap_nouge_opt(b, y, list(x), s, buf_frac=y_frac, n_p=10, negate=False)

    _mul_inplace_qcap(b, c1, d1_q, y, c0_anc, a_frac=k1_frac, d_frac=d1_len, y_frac=y_frac, q_cap=q_cap, subtract=False, reverse=True)
    _del_lookup_pad(b, t1_list, addr, c1)
    b.free(km.array(c1))

    if not keep_c2:
        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
    _add_c2_d2sq_noq2_qcap(b, c2, d2_q, y, c0_anc, c2_frac=k2_frac, d2_len=d2_len, y_frac=y_frac, q_cap=q_cap, subtract=True, reverse=True)
    _del_lookup_pad(b, t2_list, addr, c2)
    b.free(km.array(c2))
    _del_lookup_pad(b, t0_list, addr, y)
    b.free(km.array(y))

    b.x(c0_anc)
    normalize_1bit(b, list(x), e, reverse=True)
    b.free(km.array(e))
    return b.finish_circuit(), opt


if __name__ == "__main__":
    from verifiers import ProblemSpecInvSqrt, verify_invsqrt
    os.makedirs("artifacts", exist_ok=True)
    spec = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)

    print("=== Checking classical 1ph ratios ===")
    good_1ph = []
    for y_frac, c1b, c2b, d1b, d2b in [
        (27, 17, 10, 14, 12),
        (27, 16, 10, 14, 12),
        (26, 17, 10, 14, 12),
        (28, 17, 10, 14, 12),
        (27, 17, 9,  14, 11),
        (26, 17, 10, 14, 11),
        (26, 16, 10, 13, 11),
        (28, 16, 9,  13, 11),
    ]:
        o = _classical_fit_1ph(7, y_frac, c1b, c2b, d1b, d2b)
        print(f"  1ph yf={y_frac} ({c1b},{c2b},{d1b},{d2b}) -> ratio={o['ratio']:.4f}")
        if o["ratio"] < 0.99:
            good_1ph.append((y_frac, c1b, c2b, d1b, d2b))

    tests = []
    # 1. sep_x21 sweep around Q=71!
    for qc in (71, 72, 73, 74):
        tests.append((f"sep_x21_q{qc}", build_invsqrt_v20_sep_x21, dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, q_cap=qc)))
    # 2. 1-phase in-place y sweep!
    if good_1ph:
        # pick tightest yf (lowest yf, smallest c1b+c2b)
        yf, c1b, c2b, d1b, d2b = min(good_1ph, key=lambda t: (t[0], t[1], t[2], t[3], t[4]))
        for qc in (76, 80, 84, 88):
            tests.append((f"1ph_y{yf}_q{qc}_kc0", build_invsqrt_v20_1ph, dict(m=7, y_frac=yf, c1b=c1b, c2b=c2b, d1b=d1b, d2b=d2b, q_cap=qc, keep_c2=False)))
        for qc in (82, 88, 94):
            tests.append((f"1ph_y{yf}_q{qc}_kc1", build_invsqrt_v20_1ph, dict(m=7, y_frac=yf, c1b=c1b, c2b=c2b, d1b=d1b, d2b=d2b, q_cap=qc, keep_c2=True)))

    best = None
    for name, fn, kw in tests:
        try:
            c, opt = fn(**kw)
        except AssertionError as ex:
            print(f"{name:18s} SKIP  {ex}")
            continue
        path = f"artifacts/invsqrt_v20_{name}.kmb"
        c.to_file(path)
        st = c.operation_statistics()
        print(f"{name:18s} BUILT Q={c.num_qubits:3d} Toff={st.num_toffoli_like:5d} zpow={st.num_z_pow():2d} cls={opt['ratio']:.3f}")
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
        print(f"\nBEST v20: {best[1]} Score={best[0]:.1f} ({2076774.2/best[0]:.2f}x) path={best[2]}")
