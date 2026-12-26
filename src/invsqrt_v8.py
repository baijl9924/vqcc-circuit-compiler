# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""invsqrt v8 compiler: phase-factored deg=2/deg=3 with chunked coefficients, kept q2/q3,
and tight Gidney/Cuccaro multipliers!

Combines four compounding optimizations:
1. Phase factoring: t0, -p1, +p2 (, -p3) are phased separately via zero-overlap phase_overlap,
   so t0 (26 qubits) never coexists with any multiplier register!
2. Coefficient chunking (for low-QROM m=4,5,6!): splits c1 into `ch` qubits loaded and
   uncomputed via cheap QROM (30T/62T/126T), slashing multiplier + `init_and` ancillas
   from 34 qubits down to ~12 qubits -> peak Q ~ 60-68!
3. Kept q2 (and q3): keeps d2^2 live across phase_overlap(p2), cutting squarer Toffolis in HALF
   (2x instead of 4x) at zero peak-qubit cost!
4. Tests both deg=2 (m=6,7,8) and deg=3 (m=4,5) with exact bit-level residual centering on t0.
"""

from __future__ import annotations

import math
import kickmix as km
import numpy as np

from invsqrt_opt import _cheb_uncentered, _cuccaro_iadd_exact, normalize_1bit
from invsqrt_v7 import (
    _classical_mul_trunc,
    _mul_into,
    _row_add_exact_cuccaro,
    _row_add_exact_gidney_ctrl,
    _square_trunc,
    phase_overlap_signed,
)


def _classical_q3_exact(d3: np.ndarray, nd: int, nq2: int, nq3: int) -> np.ndarray:
    """Bit-exact match to computing q2 = d3^2 (nq2 bits) then q3 = q2 * d3 (nq3 bits)."""
    from invsqrt_v4 import _classical_q2_exact
    q2 = _classical_q2_exact(d3, nd, nq2)
    return _classical_mul_trunc(q2, d3, nq2, nd, nq2, nq3, nq3)


def _compute_q3_trunc(b: km.CircuitBuilder, d3: list[km.q], q2: list[km.q], q3: list[km.q],
                      *, reverse: bool = False, adder: str = "cuccaro") -> None:
    nd, nq2, nq3 = len(d3), len(q2), len(q3)
    if not reverse:
        _square_trunc(b, d3, q2, reverse=False, adder=adder)
        _mul_into(b, q2, d3, q3, a_frac=nq2, d_len=nd, out_frac=nq3, subtract=False, reverse=False, adder=adder)
        _square_trunc(b, d3, q2, reverse=True, adder=adder)
    else:
        _square_trunc(b, d3, q2, reverse=False, adder=adder)
        _mul_into(b, q2, d3, q3, a_frac=nq2, d_len=nd, out_frac=nq3, subtract=True, reverse=True, adder=adder)
        _square_trunc(b, d3, q2, reverse=True, adder=adder)


def _mul_into_chunked(
    b: km.CircuitBuilder,
    table_vals: list[int],
    n_a: int,
    addr: km.array,
    d: list[km.q],
    out: list[km.q],
    *,
    a_frac: int,
    d_len: int,
    out_frac: int,
    chunk_size: int,
    subtract: bool = False,
    reverse: bool = False,
    adder: str = "cuccaro",
) -> None:
    """Multiply-add (table_vals[addr] * d) into `out` loading only `chunk_size` bits of table at a time!"""
    n_chunks = (n_a + chunk_size - 1) // chunk_size
    c_order = range(n_chunks - 1, -1, -1) if reverse else range(n_chunks)
    for ci in c_order:
        b_lo = ci * chunk_size
        b_hi = min(n_a, b_lo + chunk_size)
        wid = b_hi - b_lo
        sub_tab = [((v >> b_lo) & ((1 << wid) - 1)) for v in table_vals]
        # Skip chunks that are identically zero!
        if not any(sub_tab):
            continue
        chunk_q = list(b.alloc_qubits(wid))
        b.init_lookup(table=sub_tab, address=addr, target=km.array(chunk_q))
        # Each bit chunk_q[u] has weight 2^(u + b_lo - a_frac) = 2^(u - (a_frac - b_lo))!
        _mul_into(
            b, chunk_q, d, out,
            a_frac=a_frac - b_lo, d_len=d_len, out_frac=out_frac,
            subtract=subtract, reverse=reverse, adder=adder,
        )
        n_pad = max(0, len(addr) - len(chunk_q))
        if n_pad:
            pad_q = list(b.alloc_qubits(n_pad))
            b.del_lookup(table=sub_tab, address=addr, target=km.array(chunk_q + pad_q))
            b.free(km.array(pad_q))
        else:
            b.del_lookup(table=sub_tab, address=addr, target=km.array(chunk_q))
        b.free(km.array(chunk_q))


def _fit_factored_v8(m: int, deg: int, g0: int, g1: int, c1b: int, c2b: int, c3b: int,
                     d1b: int, d2b: int, q2b: int, d3b: int = 0, q3b: int = 0,
                     drop0: int = 0, drop1: int = 2, chunk1: int | None = None,
                     chunk2: int | None = None):
    """Fit factored deg=2 or deg=3 with exact chunk-wise row-truncation matching."""
    from invsqrt_v4 import _classical_q2_exact
    k0_frac = 25 + g0
    p1_frac = 25 + g1
    n_addr = 1 << (m + 1)
    raw = []
    for idx in range(n_addr):
        is0 = (idx >> m) & 1
        sub = idx & ((1 << m) - 1)
        a = 1.0 + sub * (2.0 ** (-m))
        cs = _cheb_uncentered(deg, a, a + 2.0 ** (-m))
        if is0 == 0:
            cs = cs / math.sqrt(2.0)
        raw.append(cs)

    def _sc(ji: int, bits: int):
        mx = max(((-1) ** ji) * cs[ji] * (2.0 ** (-ji * m)) for cs in raw)
        ie = math.ceil(math.log2(mx * 1.01))
        return bits - ie, ie

    k1_frac, k1_int = _sc(1, c1b)
    k2_frac, k2_int = _sc(2, c2b)
    k3_frac, k3_int = _sc(3, c3b) if deg >= 3 else (0, 0)

    t0 = np.array([min((1 << k0_frac) - 1, int(round(cs[0] * (1 << k0_frac)))) for cs in raw], dtype=np.int64)
    t1 = np.array([min((1 << c1b) - 1, int(round((-cs[1]) * (1 << (k1_frac - m))))) for cs in raw], dtype=np.int64)
    t2 = np.array([min((1 << c2b) - 1, int(round(cs[2] * (1 << (k2_frac - 2 * m))))) for cs in raw], dtype=np.int64)
    t3 = np.array([min((1 << c3b) - 1, int(round((-cs[3]) * (1 << (k3_frac - 3 * m))))) for cs in raw], dtype=np.int64) if deg >= 3 else None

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

    def _cls_chunked(tab_vals, n_a, d_val, d_len, a_frac, out_frac, n_o, ch):
        if ch is None or ch >= n_a:
            return _classical_mul_trunc(tab_vals, d_val, n_a, d_len, a_frac, out_frac, n_o)
        acc = np.zeros(len(d_val), dtype=np.int64)
        mask = (1 << n_o) - 1
        for b_lo in range(0, n_a, ch):
            b_hi = min(n_a, b_lo + ch)
            wid = b_hi - b_lo
            sub_t = (tab_vals >> b_lo) & ((1 << wid) - 1)
            acc = (acc + _classical_mul_trunc(sub_t, d_val, wid, d_len, a_frac - b_lo, out_frac, n_o)) & mask
        return acc

    p1_bits = max(1, p1_frac + k1_int + 1)
    p2_bits = max(1, p1_frac + k2_int + 1)
    p1 = _cls_chunked(t1[idx_all], c1b, d1, d1_len, k1_frac, p1_frac, p1_bits, chunk1)
    p2 = _cls_chunked(t2[idx_all], c2b, q2, q2b, k2_frac, p1_frac, p2_bits, chunk2)
    p1_bits = max(1, int(p1.max()).bit_length())
    p2_bits = max(1, int(p2.max()).bit_length())

    delta_real = (
        (p1 >> drop1).astype(np.float64) * (2.0 ** (-(p1_frac - drop1)))
        - (p2 >> drop1).astype(np.float64) * (2.0 ** (-(p1_frac - drop1)))
    )
    p3_bits = 0
    d3_len = 0
    if deg >= 3:
        d3_len = min(d3b, full_d)
        d3 = (x_norm >> (full_d - d3_len)) & ((1 << d3_len) - 1)
        q3 = _classical_q3_exact(d3, d3_len, q3b, q3b)
        p3_bits = max(1, p1_frac + k3_int + 1)
        p3 = _classical_mul_trunc(t3[idx_all], q3, c3b, q3b, k3_frac, p1_frac, p3_bits)
        p3_bits = max(1, int(p3.max()).bit_length())
        delta_real = delta_real + (p3 >> drop1).astype(np.float64) * (2.0 ** (-(p1_frac - drop1)))

    # Center t0 per interval!
    t0_ph = (t0[idx_all] >> drop0).astype(np.float64) * (2.0 ** (-(k0_frac - drop0)))
    exact = (1.0 / np.sqrt(xs.astype(np.float64))) * np.ldexp(1.0, 10 - s)
    err = (t0_ph - delta_real) - exact
    order = np.argsort(idx_all, kind="mergesort")
    idx_s = idx_all[order]
    err_s = err[order]
    bnds = np.searchsorted(idx_s, np.arange(n_addr + 1))
    for i in range(n_addr):
        lo, hi = int(bnds[i]), int(bnds[i + 1])
        if lo < hi:
            mid = 0.5 * (float(err_s[lo:hi].min()) + float(err_s[lo:hi].max()))
            t0[i] = max(0, min((1 << k0_frac) - 1, int(t0[i]) - int(round(mid * (1 << k0_frac)))))

    t0_ph = (t0[idx_all] >> drop0).astype(np.float64) * (2.0 ** (-(k0_frac - drop0)))
    est = (t0_ph - delta_real) * np.ldexp(1.0, s - 10)
    ex = 1.0 / np.sqrt(xs.astype(np.float64))
    ratio = np.abs(est - ex) / (ex * 2.0 ** -24)
    wi = int(np.argmax(ratio))
    return dict(
        t0=t0, t1=t1, t2=t2, t3=t3,
        k0_frac=k0_frac, p1_frac=p1_frac, k1_frac=k1_frac, k2_frac=k2_frac, k3_frac=k3_frac,
        d1_len=d1_len, d2_len=d2_len, d3_len=d3_len, q2b=q2b, q3b=q3b,
        p1_bits=p1_bits, p2_bits=p2_bits, p3_bits=p3_bits,
        drop0=drop0, drop1=drop1,
        ratio=float(ratio[wi]), worst_x=int(xs[wi]),
    )


def build_invsqrt_v8(
    *,
    m: int = 5,
    deg: int = 3,
    g0: int = 1,
    g1: int = 4,
    c1b: int = 20,
    c2b: int = 14,
    c3b: int = 9,
    d1b: int = 16,
    d2b: int = 12,
    q2b: int = 12,
    d3b: int = 7,
    q3b: int = 7,
    drop0: int = 0,
    drop1: int = 1,
    chunk1: int = 7,
    chunk2: int | None = None,
    adder: str = "cuccaro",
) -> tuple[km.Circuit, dict]:
    """Build v8 chunked phase-factored invsqrt circuit with kept q2/q3."""
    opt = _fit_factored_v8(m, deg, g0, g1, c1b, c2b, c3b, d1b, d2b, q2b, d3b, q3b, drop0, drop1, chunk1, chunk2)
    assert opt["ratio"] < 1.0, f"Classical failed: ratio={opt['ratio']:.4f} wx={opt['worst_x']}"

    k0_frac, p1_frac = opt["k0_frac"], opt["p1_frac"]
    k1_frac, k2_frac, k3_frac = opt["k1_frac"], opt["k2_frac"], opt["k3_frac"]
    d1_len, d2_len, d3_len = opt["d1_len"], opt["d2_len"], opt["d3_len"]
    p1_bits, p2_bits, p3_bits = opt["p1_bits"], opt["p2_bits"], opt["p3_bits"]
    t0_list = opt["t0"].tolist()
    t1_list = opt["t1"].tolist()
    t2_list = opt["t2"].tolist()
    t3_list = opt["t3"].tolist() if deg >= 3 else []

    b = km.CircuitBuilder()
    x = b.create_quantum_register(22, "x")
    e = list(b.alloc_qubits(5))
    s = e[1:5]
    normalize_1bit(b, list(x), e, reverse=False)
    addr = km.array([x[21 - m + k] for k in range(m)] + [e[0]])
    full_d = 21 - m
    d1_q = list(x[full_d - d1_len:full_d])
    d2_q = list(x[full_d - d2_len:full_d])

    # Stage 1: t0 (peak Q = 22 + 5 + 26 = 53!)
    t0_sh = [v >> drop0 for v in t0_list] if drop0 else t0_list
    c0_eff = k0_frac - drop0
    c0 = list(b.alloc_qubits(c0_eff))
    b.init_lookup(table=t0_sh, address=addr, target=km.array(c0))
    phase_overlap_signed(b, c0, list(x), s, buf_frac=c0_eff, n_p=10, negate=False)
    b.del_lookup(table=t0_sh, address=addr, target=km.array(c0))
    b.free(km.array(c0))

    # Stage 2: p1 = c1 * d1 (chunked c1!)
    p1 = list(b.alloc_qubits(p1_bits))
    if chunk1 is not None and chunk1 < c1b:
        _mul_into_chunked(b, t1_list, c1b, addr, d1_q, p1, a_frac=k1_frac, d_len=d1_len,
                          out_frac=p1_frac, chunk_size=chunk1, subtract=False, reverse=False, adder=adder)
        phase_overlap_signed(b, p1[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=True)
        _mul_into_chunked(b, t1_list, c1b, addr, d1_q, p1, a_frac=k1_frac, d_len=d1_len,
                          out_frac=p1_frac, chunk_size=chunk1, subtract=True, reverse=True, adder=adder)
    else:
        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        _mul_into(b, c1, d1_q, p1, a_frac=k1_frac, d_len=d1_len, out_frac=p1_frac, subtract=False, reverse=False, adder=adder)
        b.del_lookup(table=t1_list, address=addr, target=km.array(c1))
        b.free(km.array(c1))
        phase_overlap_signed(b, p1[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=True)
        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        _mul_into(b, c1, d1_q, p1, a_frac=k1_frac, d_len=d1_len, out_frac=p1_frac, subtract=True, reverse=True, adder=adder)
        b.del_lookup(table=t1_list, address=addr, target=km.array(c1))
        b.free(km.array(c1))
    b.free(km.array(p1))

    # Stage 3: p2 = c2 * q2 (q2 KEPT ALIVE during phase_overlap(p2) -> 2x q2 instead of 4x!)
    q2 = list(b.alloc_qubits(q2b))
    _square_trunc(b, d2_q, q2, reverse=False, adder=adder)
    p2 = list(b.alloc_qubits(p2_bits))
    if chunk2 is not None and chunk2 < c2b:
        _mul_into_chunked(b, t2_list, c2b, addr, q2, p2, a_frac=k2_frac, d_len=q2b,
                          out_frac=p1_frac, chunk_size=chunk2, subtract=False, reverse=False, adder=adder)
        phase_overlap_signed(b, p2[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=False)
        _mul_into_chunked(b, t2_list, c2b, addr, q2, p2, a_frac=k2_frac, d_len=q2b,
                          out_frac=p1_frac, chunk_size=chunk2, subtract=True, reverse=True, adder=adder)
    else:
        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        _mul_into(b, c2, q2, p2, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac, subtract=False, reverse=False, adder=adder)
        b.del_lookup(table=t2_list, address=addr, target=km.array(c2))
        b.free(km.array(c2))
        phase_overlap_signed(b, p2[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=False)
        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        _mul_into(b, c2, q2, p2, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac, subtract=True, reverse=True, adder=adder)
        b.del_lookup(table=t2_list, address=addr, target=km.array(c2))
        b.free(km.array(c2))
    b.free(km.array(p2))
    _square_trunc(b, d2_q, q2, reverse=True, adder=adder)
    b.free(km.array(q2))

    # Stage 4 (deg == 3): p3 = c3 * q3 (q3 kept alive during phase_overlap(p3)!)
    if deg >= 3:
        d3_q = list(x[full_d - d3_len:full_d])
        q2_3 = list(b.alloc_qubits(q3b))
        q3 = list(b.alloc_qubits(q3b))
        _compute_q3_trunc(b, d3_q, q2_3, q3, reverse=False, adder=adder)
        b.free(km.array(q2_3))
        p3 = list(b.alloc_qubits(p3_bits))
        c3 = list(b.alloc_qubits(c3b))
        b.init_lookup(table=t3_list, address=addr, target=km.array(c3))
        _mul_into(b, c3, q3, p3, a_frac=k3_frac, d_len=q3b, out_frac=p1_frac, subtract=False, reverse=False, adder=adder)
        b.del_lookup(table=t3_list, address=addr, target=km.array(c3))
        b.free(km.array(c3))
        phase_overlap_signed(b, p3[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=True)
        c3 = list(b.alloc_qubits(c3b))
        b.init_lookup(table=t3_list, address=addr, target=km.array(c3))
        _mul_into(b, c3, q3, p3, a_frac=k3_frac, d_len=q3b, out_frac=p1_frac, subtract=True, reverse=True, adder=adder)
        b.del_lookup(table=t3_list, address=addr, target=km.array(c3))
        b.free(km.array(c3))
        b.free(km.array(p3))
        q2_3 = list(b.alloc_qubits(q3b))
        _compute_q3_trunc(b, d3_q, q2_3, q3, reverse=True, adder=adder)
        b.free(km.array(q2_3))
        b.free(km.array(q3))

    normalize_1bit(b, list(x), e, reverse=True)
    b.free(km.array(e))
    return b.finish_circuit(), opt


if __name__ == "__main__":
    from verifiers import ProblemSpecInvSqrt, verify_invsqrt
    spec = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
    cfgs = [
        ("d3_m5_ch7_cu",  dict(m=5, deg=3, g0=1, g1=4, c1b=20, c2b=14, c3b=9,  d1b=16, d2b=12, q2b=12, d3b=8, q3b=8, drop0=0, drop1=1, chunk1=7, chunk2=7, adder="cuccaro")),
        ("d3_m5_ch7_ga",  dict(m=5, deg=3, g0=1, g1=4, c1b=20, c2b=14, c3b=9,  d1b=16, d2b=12, q2b=12, d3b=8, q3b=8, drop0=0, drop1=1, chunk1=7, chunk2=7, adder="gidney_and")),
        ("d3_m5_ch5_cu",  dict(m=5, deg=3, g0=1, g1=4, c1b=20, c2b=14, c3b=9,  d1b=16, d2b=12, q2b=12, d3b=8, q3b=8, drop0=0, drop1=1, chunk1=5, chunk2=7, adder="cuccaro")),
        ("d3_m5_ch10_cu", dict(m=5, deg=3, g0=1, g1=4, c1b=20, c2b=14, c3b=9,  d1b=16, d2b=12, q2b=12, d3b=8, q3b=8, drop0=0, drop1=1, chunk1=10, chunk2=None, adder="cuccaro")),
        ("d3_m4_ch7_cu",  dict(m=4, deg=3, g0=1, g1=5, c1b=22, c2b=16, c3b=10, d1b=17, d2b=13, q2b=13, d3b=9, q3b=9, drop0=0, drop1=2, chunk1=7, chunk2=8, adder="cuccaro")),
        ("d3_m4_ch5_gc",  dict(m=4, deg=3, g0=1, g1=5, c1b=22, c2b=16, c3b=10, d1b=17, d2b=13, q2b=13, d3b=9, q3b=9, drop0=0, drop1=2, chunk1=5, chunk2=8, adder="gidney_ctrl")),
        ("d2_m6_ch9_cu",  dict(m=6, deg=2, g0=1, g1=4, c1b=18, c2b=11, c3b=0,  d1b=15, d2b=12, q2b=12, d3b=0, q3b=0, drop0=0, drop1=1, chunk1=9, chunk2=None, adder="cuccaro")),
        ("d2_m6_ch6_cu",  dict(m=6, deg=2, g0=1, g1=4, c1b=18, c2b=11, c3b=0,  d1b=15, d2b=12, q2b=12, d3b=0, q3b=0, drop0=0, drop1=1, chunk1=6, chunk2=None, adder="cuccaro")),
        ("d2_m7_ch9_cu",  dict(m=7, deg=2, g0=1, g1=4, c1b=17, c2b=10, c3b=0,  d1b=14, d2b=12, q2b=12, d3b=0, q3b=0, drop0=0, drop1=1, chunk1=9, chunk2=None, adder="cuccaro")),
    ]
    for name, kw in cfgs:
        kw_fit = {k: v for k, v in kw.items() if k != "adder"}
        opt = _fit_factored_v8(**kw_fit)
        print(f"cls {name:14s}: ratio={opt['ratio']:.4f} wx={opt['worst_x']} p1={opt['p1_bits']} p2={opt['p2_bits']} p3={opt['p3_bits']}")
        if opt["ratio"] < 0.99:
            c, _ = build_invsqrt_v8(**kw)
            path = f"artifacts/invsqrt_v8_{name}.kmb"
            c.to_file(path)
            r = verify_invsqrt(path, spec, max_workers=8, exact_single_shot=True)
            print(
                f"  PASS  Q={int(r['num_qubits']):3d} Toff={r['toffoli_count']:6.0f} "
                f"n_rot={r.get('num_rotations', -1)} Teq={r['toffoli_equivalent']:7.1f} "
                f"Score={r['score']:10.1f} w/tol={r['worst_error_over_tolerance']:.3f} ({r['seconds']:.1f}s)"
            )
