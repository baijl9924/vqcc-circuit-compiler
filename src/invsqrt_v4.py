# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""invsqrt v4 compiler: q2=T(d2^2) + single-borrow + merged QROM + exact per-interval t0 centering.

Target: push Benchmark I (invsqrt) score from 2,076,774 (baseline) down toward ~100,000 (20x+ speedup),
verified across all 3,133,452 domain inputs with kickmix==1.0.0.
"""

from __future__ import annotations

import math
import kickmix as km
import numpy as np

from invsqrt_opt import (
    _cheb_uncentered,
    _inc_dec_from_flag,
    _merge_tables,
    normalize_1bit,
    phase_overlap,
)
from invsqrt_opt_v3 import _ctrl_add_sub_slice


def _compute_q2_square_trunc(b: km.CircuitBuilder, d2: list[km.q], q2: list[km.q],
                             *, reverse: bool = False) -> None:
    """Compute (or uncompute) q2 ^= (d2 * d2) >> (2*len(d2) - len(q2)) using exact row additions!

    Wait: bit d2[i] has weight 2^(i - nd). Diagonal d2[i]^2 has weight 2^(2i - 2nd) -> q2 bit
    index k = 2i - 2nd + nq. Cross term 2*d2[i]*d2[j] (i < j) lands at k = i + j + 1 - 2nd + nq.
    Note: matches exact integer (d2 * d2) >> (2*nd - nq) EXCEPT per-row truncation of bits < 0!
    So let's also compute the exact matching function in Python for table fitting!
    """
    nd = len(d2)
    nq = len(q2)
    if not reverse:
        # Diagonal CNOTs
        for i in range(nd):
            k = 2 * i - 2 * nd + nq
            if 0 <= k < nq:
                b.cx(d2[i], q2[k])
        # Cross rows (grouped by i, width <= nq)
        for i in range(nd):
            sh = i + 1 - 2 * nd + nq
            j_lo = max(i + 1, -sh)
            j_hi = min(nd, nq - sh)
            if j_lo >= j_hi:
                continue
            k_lo = j_lo + sh
            row = d2[j_lo:j_hi]
            # Uncontrolled iadd of (d2[i] & row) into q2[k_lo:nq]
            _ctrl_add_sub_slice(b, d2[i], row, q2[k_lo:nq], None, subtract=False, adder="gidney_ctrl")
    else:
        for i in range(nd - 1, -1, -1):
            sh = i + 1 - 2 * nd + nq
            j_lo = max(i + 1, -sh)
            j_hi = min(nd, nq - sh)
            if j_lo >= j_hi:
                continue
            k_lo = j_lo + sh
            row = d2[j_lo:j_hi]
            _ctrl_add_sub_slice(b, d2[i], row, q2[k_lo:nq], None, subtract=True, adder="gidney_ctrl")
        for i in range(nd):
            k = 2 * i - 2 * nd + nq
            if 0 <= k < nq:
                b.cx(d2[i], q2[k])


def _classical_q2_exact(d2: np.ndarray, nd: int, nq: int) -> np.ndarray:
    """Bit-exact NumPy match to _compute_q2_square_trunc (row-truncated square)."""
    out = np.zeros(len(d2), dtype=np.int64)
    mask = (1 << nq) - 1
    for i in range(nd):
        k = 2 * i - 2 * nd + nq
        if 0 <= k < nq:
            out ^= ((d2 >> i) & 1).astype(np.int64) << k
    for i in range(nd):
        sh = i + 1 - 2 * nd + nq
        j_lo = max(i + 1, -sh)
        j_hi = min(nd, nq - sh)
        if j_lo >= j_hi:
            continue
        k_lo = j_lo + sh
        row = ((d2 >> j_lo) & ((1 << (j_hi - j_lo)) - 1)).astype(np.int64)
        bi = ((d2 >> i) & 1).astype(np.int64)
        out = (out + bi * (row << k_lo)) & mask
    return out


def _fit_v4_tables(m: int, g: int, c1b: int, c2b: int, d1b: int, d2b: int, q2b: int, drop_buf_lsbs: int = 0):
    k0_frac = 25 + g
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

    t0 = np.array([min((1 << k0_frac) - 1, int(round(cs[0] * (1 << k0_frac)))) for cs in raw], dtype=np.int64)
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
    q2 = _classical_q2_exact(d2, d2_len, q2b)

    # Evaluate residual without t0 (only -c1*d1 + c2*q2)!
    delta_buf = np.zeros(len(xs), dtype=np.int64)
    tv1 = t1[idx_all]
    for j in range(d1_len):
        sh = (j - d1_len) + k0_frac - k1_frac
        row = (tv1 << sh) if sh >= 0 else (tv1 >> (-sh))
        delta_buf -= ((d1 >> j) & 1).astype(np.int64) * row
    tv2 = t2[idx_all]
    for j in range(q2b):
        sh = (j - q2b) + k0_frac - k2_frac
        row = (tv2 << sh) if sh >= 0 else (tv2 >> (-sh))
        delta_buf += ((q2 >> j) & 1).astype(np.int64) * row

    buf = t0[idx_all] + delta_buf
    # Exact target in units of 2^-k0_frac (relative to normalized 2^(s - 10))
    exact_buf = (1.0 / np.sqrt(xs.astype(np.float64))) * np.ldexp(1.0, k0_frac + 10 - s)
    err = buf.astype(np.float64) - exact_buf

    # Center t0[i] per interval!
    order = np.argsort(idx_all, kind="mergesort")
    idx_s = idx_all[order]
    err_s = err[order]
    bnds = np.searchsorted(idx_s, np.arange(n_addr + 1))
    for i in range(n_addr):
        lo, hi = int(bnds[i]), int(bnds[i + 1])
        if lo < hi:
            mid = 0.5 * (float(err_s[lo:hi].min()) + float(err_s[lo:hi].max()))
            t0[i] = max(0, min((1 << k0_frac) - 1, int(t0[i]) - int(round(mid))))

    buf = t0[idx_all] + delta_buf
    # Check overflow/underflow
    assert buf.min() >= 0 and buf.max() < (1 << k0_frac), f"buf range [{buf.min()}, {buf.max()}]"
    # Note: we phase buf[drop_buf_lsbs : k0_frac], weight 2^(-k0_frac + drop_buf_lsbs)
    est = (buf >> drop_buf_lsbs).astype(np.float64) * np.ldexp(1.0, s - 10 - (k0_frac - drop_buf_lsbs))
    ex = 1.0 / np.sqrt(xs.astype(np.float64))
    ratio = np.abs(est - ex) / (ex * 2.0 ** -24)
    wi = int(np.argmax(ratio))
    return dict(
        t0=t0, t1=t1, t2=t2, k0_frac=k0_frac, k1_frac=k1_frac, k2_frac=k2_frac,
        k1_int=k1_int, k2_int=k2_int, d1_len=d1_len, d2_len=d2_len, q2b=q2b,
        ratio=float(ratio[wi]), worst_x=int(xs[wi]),
    )


def build_invsqrt_v4(
    *,
    m: int = 7,
    g: int = 2,
    c1b: int = 16,
    c2b: int = 9,
    d1b: int = 14,
    d2b: int = 11,
    q2b: int = 11,
    drop_buf_lsbs: int = 1,
    adder: str = "gidney_ctrl",
    qrom_mode: str = "merged",  # "merged" | "split_c0" | "split_all"
) -> tuple[km.Circuit, dict]:
    """Build v4 optimized invsqrt circuit for n_p=10."""
    opt = _fit_v4_tables(m, g, c1b, c2b, d1b, d2b, q2b, drop_buf_lsbs=drop_buf_lsbs)
    assert opt["ratio"] < 1.0, f"Classical check failed: ratio={opt['ratio']:.4f} wx={opt['worst_x']}"

    t0_list = opt["t0"].tolist()
    t1_list = opt["t1"].tolist()
    t2_list = opt["t2"].tolist()
    k0_frac, k1_frac, k2_frac = opt["k0_frac"], opt["k1_frac"], opt["k2_frac"]
    k1_int, k2_int = opt["k1_int"], opt["k2_int"]
    d1_len, d2_len = opt["d1_len"], opt["d2_len"]
    c0b = k0_frac
    W1 = min(c0b, k0_frac + k1_int)
    W2 = min(c0b, k0_frac + k2_int)
    assert max(t1_list) * (2.0 ** (-k1_frac)) < (2.0 ** k1_int)
    assert max(t2_list) * (2.0 ** (-k2_frac)) < (2.0 ** k2_int)

    n_p = 10
    w = 22
    b = km.CircuitBuilder()
    x = b.create_quantum_register(w, "x")
    e = b.alloc_qubits(5)
    s = list(e[1:5])

    normalize_1bit(b, list(x), list(e), reverse=False)
    addr = km.array([x[21 - m + k] for k in range(m)] + [e[0]])
    full_d = 21 - m
    d1_q = list(x[full_d - d1_len:full_d])
    d2_q = list(x[full_d - d2_len:full_d])

    def _run_c1(buf, c1, bw, subtract: bool, reverse: bool):
        rng = range(d1_len - 1, -1, -1) if reverse else range(d1_len)
        for j in rng:
            sh = (j - d1_len) + k0_frac - k1_frac
            i_lo = max(0, -sh)
            i_hi = min(c1b, W1 - sh)
            if i_lo >= i_hi:
                continue
            _ctrl_add_sub_slice(b, d1_q[j], c1[i_lo:i_hi], buf[i_lo + sh:W1], bw, subtract=subtract, adder=adder)

    def _run_c2(buf, c2, q2, bw, subtract: bool, reverse: bool):
        rng = range(q2b - 1, -1, -1) if reverse else range(q2b)
        for j in rng:
            sh = (j - q2b) + k0_frac - k2_frac
            i_lo = max(0, -sh)
            i_hi = min(c2b, W2 - sh)
            if i_lo >= i_hi:
                continue
            _ctrl_add_sub_slice(b, q2[j], c2[i_lo:i_hi], buf[i_lo + sh:W2], bw, subtract=subtract, adder=adder)

    if qrom_mode == "merged":
        tab_all = _merge_tables([t0_list, t1_list, t2_list], [c0b, c1b, c2b])
        buf = list(b.alloc_qubits(c0b))
        c1 = list(b.alloc_qubits(c1b))
        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=tab_all, address=addr, target=km.array(buf + c1 + c2))
        bw1 = b.alloc_qubits(1)[0]
        _run_c1(buf, c1, bw1, subtract=True, reverse=False)
        _inc_dec_from_flag(b, bw1, buf[W1:], sub=True)
        b.del_lookup(table=t1_list, address=addr, target=km.array(c1))
        b.free(km.array(c1))

        # Now compute q2 = d2^2 using the freed c1 qubits!!
        q2 = list(b.alloc_qubits(q2b))
        _compute_q2_square_trunc(b, d2_q, q2, reverse=False)
        bw2 = b.alloc_qubits(1)[0]
        _run_c2(buf, c2, q2, bw2, subtract=False, reverse=False)
        _inc_dec_from_flag(b, bw2, buf[W2:], sub=False)
        _compute_q2_square_trunc(b, d2_q, q2, reverse=True)
        b.free(km.array(q2))
        b.del_lookup(table=t2_list, address=addr, target=km.array(c2))
        b.free(km.array(c2))

        # Phase ONLY buf[drop_buf_lsbs:]!
        phase_overlap(b, buf[drop_buf_lsbs:], list(x), list(s), buf_frac=k0_frac - drop_buf_lsbs, n_p=n_p)

        # Reverse!
        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        q2 = list(b.alloc_qubits(q2b))
        _compute_q2_square_trunc(b, d2_q, q2, reverse=False)
        _inc_dec_from_flag(b, bw2, buf[W2:], sub=True)
        _run_c2(buf, c2, q2, bw2, subtract=True, reverse=True)
        b.free(bw2)
        _compute_q2_square_trunc(b, d2_q, q2, reverse=True)
        b.free(km.array(q2))

        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        _inc_dec_from_flag(b, bw1, buf[W1:], sub=False)
        _run_c1(buf, c1, bw1, subtract=False, reverse=True)
        b.free(bw1)

        b.del_lookup(table=tab_all, address=addr, target=km.array(buf + c1 + c2))
        b.free(km.array(c2))
        b.free(km.array(c1))
        b.free(km.array(buf))

    elif qrom_mode == "split_c0":
        # Load c0 first, then (c1, c2) one at a time? Wait: load c0 & c1, free c1, then load c2!
        # Better: keep buf alive (no c0 re-lookup), load c1 -> sub -> free c1 -> load c2 -> add -> free c2!
        buf = list(b.alloc_qubits(c0b))
        b.init_lookup(table=t0_list, address=addr, target=km.array(buf))

        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        bw1 = b.alloc_qubits(1)[0]
        _run_c1(buf, c1, bw1, subtract=True, reverse=False)
        _inc_dec_from_flag(b, bw1, buf[W1:], sub=True)
        b.del_lookup(table=t1_list, address=addr, target=km.array(c1))
        b.free(km.array(c1))

        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        q2 = list(b.alloc_qubits(q2b))
        _compute_q2_square_trunc(b, d2_q, q2, reverse=False)
        bw2 = b.alloc_qubits(1)[0]
        _run_c2(buf, c2, q2, bw2, subtract=False, reverse=False)
        _inc_dec_from_flag(b, bw2, buf[W2:], sub=False)
        _compute_q2_square_trunc(b, d2_q, q2, reverse=True)
        b.free(km.array(q2))
        b.del_lookup(table=t2_list, address=addr, target=km.array(c2))
        b.free(km.array(c2))

        phase_overlap(b, buf[drop_buf_lsbs:], list(x), list(s), buf_frac=k0_frac - drop_buf_lsbs, n_p=n_p)

        # Reverse
        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        q2 = list(b.alloc_qubits(q2b))
        _compute_q2_square_trunc(b, d2_q, q2, reverse=False)
        _inc_dec_from_flag(b, bw2, buf[W2:], sub=True)
        _run_c2(buf, c2, q2, bw2, subtract=True, reverse=True)
        b.free(bw2)
        _compute_q2_square_trunc(b, d2_q, q2, reverse=True)
        b.free(km.array(q2))
        b.del_lookup(table=t2_list, address=addr, target=km.array(c2))
        b.free(km.array(c2))

        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        _inc_dec_from_flag(b, bw1, buf[W1:], sub=False)
        _run_c1(buf, c1, bw1, subtract=False, reverse=True)
        b.free(bw1)
        b.del_lookup(table=t1_list, address=addr, target=km.array(c1))
        b.free(km.array(c1))

        b.del_lookup(table=t0_list, address=addr, target=km.array(buf))
        b.free(km.array(buf))

    normalize_1bit(b, list(x), list(e), reverse=True)
    b.free(e)
    return b.finish_circuit(), opt


if __name__ == "__main__":
    import os
    from verifiers import ProblemSpecInvSqrt, verify_invsqrt
    os.makedirs("artifacts", exist_ok=True)
    spec = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
    configs = [
        ("v4_m7_merged_cu", dict(m=7, g=2, c1b=15, c2b=9, d1b=14, d2b=11, q2b=11, drop_buf_lsbs=2, adder="cuccaro", qrom_mode="merged")),
        ("v4_m7_merged_gc", dict(m=7, g=2, c1b=15, c2b=9, d1b=14, d2b=11, q2b=11, drop_buf_lsbs=2, adder="gidney_ctrl", qrom_mode="merged")),
        ("v4_m7_split_gc",  dict(m=7, g=2, c1b=15, c2b=9, d1b=14, d2b=11, q2b=11, drop_buf_lsbs=2, adder="gidney_ctrl", qrom_mode="split_c0")),
        ("v4_m7_merged_d1", dict(m=7, g=2, c1b=15, c2b=9, d1b=14, d2b=11, q2b=11, drop_buf_lsbs=1, adder="gidney_ctrl", qrom_mode="merged")),
        ("v4_m7_merged_d0", dict(m=7, g=2, c1b=15, c2b=9, d1b=14, d2b=11, q2b=11, drop_buf_lsbs=0, adder="gidney_ctrl", qrom_mode="merged")),
        ("v4_m8_merged_gc", dict(m=8, g=2, c1b=15, c2b=8, d1b=13, d2b=9,  q2b=9,  drop_buf_lsbs=2, adder="gidney_ctrl", qrom_mode="merged")),
        ("v4_m8_split_gc",  dict(m=8, g=2, c1b=15, c2b=8, d1b=13, d2b=9,  q2b=9,  drop_buf_lsbs=2, adder="gidney_ctrl", qrom_mode="split_c0")),
    ]
    for name, kw in configs:
        c, opt = build_invsqrt_v4(**kw)
        path = f"artifacts/invsqrt_{name}.kmb"
        c.to_file(path)
        r = verify_invsqrt(path, spec, max_workers=8, exact_single_shot=True)
        print(f"{name:18s} PASS  Q={r['num_qubits']:3d} Toff={r['toffoli_count']:6.0f} Teq={r['toffoli_equivalent']:7.1f} Score={r['score']:10.1f} w/tol={r['worst_error_over_tolerance']:.3f} ({r['seconds']:.1f}s)")
