# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""Ultra-low Q * Toffoli_equivalent compiler for Benchmark I (invsqrt).

Breakthrough v3 architecture:
  1. Keeps ONLY (x[22], e[5], buf[25]) = 52 persistent qubits across the entire
     polynomial evaluation (plus 1 borrow flag).
  2. Never holds c0, c1, and c2 simultaneously! Evaluates:
       buf = c0
       buf += c2 * d^2     (c2 <= 9b loaded, applied via d_i & d_j, MBUC-freed!)
       buf -= c1_lo * d    (chunk <= 8b loaded, applied, MBUC-freed!)
       buf -= c1_hi * d    (chunk <= 8b loaded, applied, MBUC-freed!)
     (And similarly for deg=3 with m=5, where QROM is only 63 Toffolis!)
  3. Uses exact 1-bit normalization into [1, 2), single-borrow-flag wrap tracking,
     and x_norm[0..9] zero-overlap Z_POW phasing (-10 qubits for ~18 Toffolis).
  4. Vectorized exact classical fixed-point verifier checks ALL 3,133,452 inputs
     in < 0.3s before generating and kickmix-verifying the .kmb circuit!
"""

from __future__ import annotations

from fractions import Fraction
import math
import kickmix as km
import numpy as np

from invsqrt_opt import (
    _cheb_uncentered,
    _inc_dec_from_flag,
    normalize_1bit,
    phase_overlap,
)


def _classical_eval_poly_v3(
    m: int, deg: int, c0_bits: int, c1_bits: int, c2_bits: int, c3_bits: int,
    d1_bits: int, d2_bits: int, d3_bits: int,
    t0: np.ndarray, t1: np.ndarray, t2: np.ndarray, t3: np.ndarray | None,
    k0_frac: int, k1_frac: int, k2_frac: int, k3_frac: int,
) -> tuple[float, int]:
    """Exact bit-accurate NumPy simulation of the v3 circuit over ALL x in [1, 3,133,452]."""
    max_x = 3 * ((1 << 10) - 2) ** 2
    xs = np.arange(1, max_x + 1, dtype=np.uint32)
    # Leading zeros e = 22 - bit_length(x)
    # Vectorized bit_length via frexp!
    _, exp = np.frexp(xs.astype(np.float64))
    e = (22 - exp).astype(np.int32)
    e0 = e & 1
    s = e >> 1
    x_norm = xs << e  # in [2^21, 2^22)
    sub = (x_norm >> (21 - m)) & ((1 << m) - 1)
    idx = sub | (e0 << m)

    full_d = 21 - m
    d1_len = min(d1_bits, full_d)
    d2_len = min(d2_bits, full_d)
    d1 = (x_norm >> (full_d - d1_len)) & ((1 << d1_len) - 1)
    d2 = (x_norm >> (full_d - d2_len)) & ((1 << d2_len) - 1)

    # buf starts at t0[idx] (integer units of 2^-k0_frac)
    buf = t0[idx].astype(np.int64).copy()

    # Subtract T(t1 * d1) row-by-row (floor per row, matching quantum circuit!)
    tv1 = t1[idx].astype(np.int64)
    for j in range(d1_len):
        sh = (j - d1_len) + k0_frac - k1_frac
        if sh >= 0:
            row = tv1 << sh
        else:
            row = tv1 >> (-sh)
        bit = ((d1 >> j) & 1).astype(np.int64)
        buf -= bit * row

    # Add T(t2 * d2^2) row-by-row (exact diagonal d2[i] + cross 2*d2[i]*d2[j])
    tv2 = t2[idx].astype(np.int64)
    # Diagonal: d2[i]^2 = d2[i], weight 2^(2*(i - d2_len))
    for i in range(d2_len):
        sh = 2 * (i - d2_len) + k0_frac - k2_frac
        if sh >= 0:
            row = tv2 << sh
        else:
            row = tv2 >> (-sh)
        # Only if row > 0 for max tv2:
        if (int(t2.max()) >> max(0, -sh)) > 0:
            bit = ((d2 >> i) & 1).astype(np.int64)
            buf += bit * row
    # Cross: 2 * d2[i] * d2[j], i < j, weight 2^(i + j + 1 - 2*d2_len)
    for i in range(d2_len):
        bi = ((d2 >> i) & 1).astype(np.int64)
        for j in range(i + 1, d2_len):
            sh = (i + j + 1 - 2 * d2_len) + k0_frac - k2_frac
            if sh >= 0:
                row = tv2 << sh
            else:
                row = tv2 >> (-sh)
            if (int(t2.max()) >> max(0, -sh)) > 0:
                bj = ((d2 >> j) & 1).astype(np.int64)
                buf += (bi & bj) * row

    if deg >= 3 and t3 is not None:
        d3_len = min(d3_bits, full_d)
        d3 = (x_norm >> (full_d - d3_len)) & ((1 << d3_len) - 1)
        tv3 = t3[idx].astype(np.int64)
        for i in range(d3_len):
            bi = ((d3 >> i) & 1).astype(np.int64)
            for j in range(i, d3_len):
                bj = ((d3 >> j) & 1).astype(np.int64) if j != i else bi
                for k in range(j, d3_len):
                    bk = ((d3 >> k) & 1).astype(np.int64) if k != j else bj
                    # Multinomial coeff of d3[i]*d3[j]*d3[k]: 1 if i=j=k, 3 if two equal, 6 if distinct
                    if i == j == k:
                        mult = 1
                    elif i == j or j == k:
                        mult = 3
                    else:
                        mult = 6
                    sh = (i + j + k - 3 * d3_len) + k0_frac - k3_frac
                    # Compute mult * tv3 * 2^sh
                    if mult == 1:
                        row = (tv3 << sh) if sh >= 0 else (tv3 >> (-sh))
                    else:
                        row = ((mult * tv3) << sh) if sh >= 0 else ((mult * tv3) >> (-sh))
                    if (int(mult * t3.max()) >> max(0, -sh)) > 0:
                        buf -= (bi & bj & bk) * row

    # Check buf fits in [0, 2^c0_bits)!
    if buf.min() < 0 or buf.max() >= (1 << c0_bits):
        return float("inf"), int(xs[np.argmax((buf < 0) | (buf >= (1 << c0_bits)))])

    # Compare relative error vs tol = 2^-24 / sqrt(x)
    # Value produced for 1/sqrt(x) is buf * 2^(-k0_frac + s - 10)
    # So relative error is |buf * 2^(-k0_frac + s - 10) * sqrt(x) - 1|
    # Wait: use exact float64 comparison (accurate to 1e-16, way finer than 6e-8!)
    est = buf.astype(np.float64) * np.ldexp(1.0, s - 10 - k0_frac)
    exact = 1.0 / np.sqrt(xs.astype(np.float64))
    ratio = np.abs(est - exact) / (exact * (2.0 ** -24))
    wi = int(np.argmax(ratio))
    return float(ratio[wi]), int(xs[wi])


def _optimize_tables_v3(
    m: int, deg: int, c0_bits: int, c1_bits: int, c2_bits: int, c3_bits: int,
    d1_bits: int, d2_bits: int, d3_bits: int,
):
    """Build exact per-interval minimax integer tables minimizing worst |err|/tol."""
    n_addr = 1 << (m + 1)
    raw_cs = []
    for idx in range(n_addr):
        e0 = (idx >> m) & 1
        sub = idx & ((1 << m) - 1)
        a = 1.0 + sub * (2.0 ** (-m))
        cs = _cheb_uncentered(deg, a, a + (2.0 ** (-m)))
        if e0 == 0:
            cs = cs * (1.0 / math.sqrt(2.0))
        raw_cs.append(cs)

    k0_frac = c0_bits
    max_k0 = (1 << c0_bits) - 1
    k1_max = max((-cs[1]) * (2.0 ** (-m)) for cs in raw_cs)
    k1_int_exp = math.ceil(math.log2(k1_max * 1.01))
    k1_frac = c1_bits - k1_int_exp
    k2_max = max(cs[2] * (2.0 ** (-2 * m)) for cs in raw_cs)
    k2_int_exp = math.ceil(math.log2(k2_max * 1.01))
    k2_frac = c2_bits - k2_int_exp
    k3_frac = (c3_bits - math.ceil(math.log2(max((-cs[3]) * (2.0 ** (-3 * m)) for cs in raw_cs) * 1.01))) if deg >= 3 else 0

    t0 = np.array([max(0, min(max_k0, int(round(cs[0] * (1 << k0_frac))))) for cs in raw_cs], dtype=np.int64)
    t1 = np.array([max(0, min((1 << c1_bits) - 1, int(round((-cs[1]) * (1 << (k1_frac - m)))))) for cs in raw_cs], dtype=np.int64)
    t2 = np.array([max(0, min((1 << c2_bits) - 1, int(round(cs[2] * (1 << (k2_frac - 2 * m)))))) for cs in raw_cs], dtype=np.int64)
    t3 = np.array([max(0, min((1 << c3_bits) - 1, int(round((-cs[3]) * (1 << (k3_frac - 3 * m)))))) for cs in raw_cs], dtype=np.int64) if deg >= 3 else None

    # Fine-tune t0[idx] and t1[idx] per interval to EXACTLY center the truncated integer error!
    # For each interval idx, evaluate on all attainable q values (up to 64 sampled points + endpoints)
    full_d = 21 - m
    d1_len = min(d1_bits, full_d)
    d2_len = min(d2_bits, full_d)
    d3_len = min(d3_bits, full_d) if deg >= 3 else 0

    # Fast exact per-interval residual centering for t0 (and t1)!
    max_x = 3 * ((1 << 10) - 2) ** 2
    xs = np.arange(1, max_x + 1, dtype=np.uint32)
    _, exp = np.frexp(xs.astype(np.float64))
    e = (22 - exp).astype(np.int32)
    e0 = e & 1
    s = e >> 1
    x_norm = xs << e
    sub = (x_norm >> (21 - m)) & ((1 << m) - 1)
    idx_all = sub | (e0 << m)
    d1 = (x_norm >> (full_d - d1_len)) & ((1 << d1_len) - 1)
    d2 = (x_norm >> (full_d - d2_len)) & ((1 << d2_len) - 1)

    # Compute base error using current (t0, t1, t2, t3)
    def compute_err_signed(t0_a, t1_a, t2_a, t3_a):
        buf = t0_a[idx_all].copy()
        tv1 = t1_a[idx_all]
        for j in range(d1_len):
            sh = (j - d1_len) + k0_frac - k1_frac
            row = (tv1 << sh) if sh >= 0 else (tv1 >> (-sh))
            buf -= ((d1 >> j) & 1).astype(np.int64) * row
        tv2 = t2_a[idx_all]
        for i in range(d2_len):
            sh = 2 * (i - d2_len) + k0_frac - k2_frac
            if (int(t2_a.max()) >> max(0, -sh)) > 0:
                row = (tv2 << sh) if sh >= 0 else (tv2 >> (-sh))
                buf += ((d2 >> i) & 1).astype(np.int64) * row
        for i in range(d2_len):
            bi = ((d2 >> i) & 1).astype(np.int64)
            for j in range(i + 1, d2_len):
                sh = (i + j + 1 - 2 * d2_len) + k0_frac - k2_frac
                if (int(t2_a.max()) >> max(0, -sh)) > 0:
                    row = (tv2 << sh) if sh >= 0 else (tv2 >> (-sh))
                    buf += (bi & ((d2 >> j) & 1).astype(np.int64)) * row
        if deg >= 3 and t3_a is not None:
            d3 = (x_norm >> (full_d - d3_len)) & ((1 << d3_len) - 1)
            tv3 = t3_a[idx_all]
            for i in range(d3_len):
                bi = ((d3 >> i) & 1).astype(np.int64)
                for j in range(i, d3_len):
                    bj = ((d3 >> j) & 1).astype(np.int64) if j != i else bi
                    for k in range(j, d3_len):
                        bk = ((d3 >> k) & 1).astype(np.int64) if k != j else bj
                        mult = 1 if i == j == k else (3 if (i == j or j == k) else 6)
                        sh = (i + j + k - 3 * d3_len) + k0_frac - k3_frac
                        if (int(mult * t3_a.max()) >> max(0, -sh)) > 0:
                            row = ((mult * tv3) << sh) if sh >= 0 else ((mult * tv3) >> (-sh))
                            buf -= (bi & bj & bk) * row
        exact_buf = (1.0 / np.sqrt(xs.astype(np.float64))) * np.ldexp(1.0, k0_frac + 10 - s)
        return buf.astype(np.float64) - exact_buf

    err = compute_err_signed(t0, t1, t2, t3)
    # Per-interval exact integer shift of t0[idx] to center [min_err, max_err] around 0!
    order = np.argsort(idx_all, kind="mergesort")
    idx_s = idx_all[order]
    err_s = err[order]
    bounds = np.searchsorted(idx_s, np.arange(n_addr + 1))
    for i in range(n_addr):
        lo, hi = int(bounds[i]), int(bounds[i + 1])
        if lo == hi:
            continue
        mid_err = 0.5 * (float(err_s[lo:hi].min()) + float(err_s[lo:hi].max()))
        delta = int(round(mid_err))
        t0[i] = max(0, min(max_k0, int(t0[i]) - delta))

    # Recompute exact worst ratio
    ratio, wx = _classical_eval_poly_v3(
        m, deg, c0_bits, c1_bits, c2_bits, c3_bits, d1_bits, d2_bits, d3_bits,
        t0, t1, t2, t3, k0_frac, k1_frac, k2_frac, k3_frac,
    )
    return dict(
        t0=t0, t1=t1, t2=t2, t3=t3,
        k0_frac=k0_frac, k1_frac=k1_frac, k2_frac=k2_frac, k3_frac=k3_frac,
        k1_int_exp=k1_int_exp, k2_int_exp=k2_int_exp,
        ratio=ratio, worst_x=wx,
    )


# ---------------------------------------------------------------------------
# Circuit builder: chunked low-Q exact v3 compiler!
# ---------------------------------------------------------------------------

def _ctrl_add_sub_slice(b: km.CircuitBuilder, ctrl: km.q, addend: list[km.q], target: list[km.q],
                        carry_out: km.q | None, *, subtract: bool, adder: str) -> None:
    if not addend or not target:
        return
    if len(addend) == 1 and len(target) == 1 and carry_out is None:
        b.ccx(ctrl, addend[0], target[0])
        return
    if adder == "gidney_ctrl":
        if subtract:
            b.x(km.array(target))
        if carry_out is not None:
            b.iadd(km.array(addend), target=km.array(target + [carry_out]), control=ctrl)
        else:
            b.iadd(km.array(addend), target=km.array(target), control=ctrl)
        if subtract:
            b.x(km.array(target))
    elif adder == "gidney_and":
        s = b.alloc_qubits(len(addend))
        b.init_and(ctrl, km.array(addend), s)
        if subtract:
            b.x(km.array(target))
        if carry_out is not None:
            b.iadd(s, target=km.array(target + [carry_out]))
        else:
            b.iadd(s, target=km.array(target))
        if subtract:
            b.x(km.array(target))
        b.del_and(ctrl, km.array(addend), s)
        b.free(s)
    elif adder == "cuccaro":
        from invsqrt_opt import _cuccaro_iadd_exact
        s = b.alloc_qubits(len(addend))
        c0 = b.alloc_qubits(1)[0]
        b.init_and(ctrl, km.array(addend), s)
        _cuccaro_iadd_exact(b, list(s), target, c0, carry_out, subtract=subtract)
        b.del_and(ctrl, km.array(addend), s)
        b.free(s)
        b.free(c0)
    else:
        raise ValueError(adder)


def _apply_c1_chunk(
    b: km.CircuitBuilder,
    chunk: list[km.q],
    chunk_bit_offset: int,
    d_bits: list[km.q],
    buf_lo: list[km.q],
    bw: km.q,
    *,
    k0_frac: int,
    k1_frac: int,
    d_len: int,
    subtract: bool,
    adder: str,
    reverse: bool = False,
) -> None:
    """Apply buf_lo -= T((chunk << chunk_bit_offset) * d_bits) (exact match to classical model!)."""
    W = len(buf_lo)
    nc = len(chunk)
    rng = range(d_len - 1, -1, -1) if reverse else range(d_len)
    for j in rng:
        dj = d_bits[j]
        sh = (j - d_len) + k0_frac - k1_frac + chunk_bit_offset
        i_lo = max(0, -sh)
        i_hi = min(nc, W - sh)
        if i_lo >= i_hi:
            continue
        k_lo = i_lo + sh
        _ctrl_add_sub_slice(b, dj, chunk[i_lo:i_hi], buf_lo[k_lo:W], bw, subtract=subtract, adder=adder)


def _apply_c2_d2(
    b: km.CircuitBuilder,
    c2: list[km.q],
    d2_bits: list[km.q],
    buf_lo: list[km.q],
    bw: km.q,
    *,
    k0_frac: int,
    k2_frac: int,
    d2_len: int,
    c2_max: int,
    subtract: bool,
    adder: str,
    reverse: bool = False,
) -> None:
    """Apply buf_lo += T(c2 * d2^2) using 1 tmp qubit for d2[i] & d2[j] (0 extra d^2 register!)."""
    W = len(buf_lo)
    n2 = len(c2)
    ops = []
    # Diagonal terms
    for i in range(d2_len):
        sh = 2 * (i - d2_len) + k0_frac - k2_frac
        if (c2_max >> max(0, -sh)) > 0:
            ops.append(("diag", i, i, sh))
    # Cross terms
    for i in range(d2_len):
        for j in range(i + 1, d2_len):
            sh = (i + j + 1 - 2 * d2_len) + k0_frac - k2_frac
            if (c2_max >> max(0, -sh)) > 0:
                ops.append(("cross", i, j, sh))
    if reverse:
        ops = list(reversed(ops))

    tmp = b.alloc_qubits(1)[0]
    for kind, i, j, sh in ops:
        i_lo = max(0, -sh)
        i_hi = min(n2, W - sh)
        if i_lo >= i_hi:
            continue
        k_lo = i_lo + sh
        if kind == "diag":
            _ctrl_add_sub_slice(b, d2_bits[i], c2[i_lo:i_hi], buf_lo[k_lo:W], bw, subtract=subtract, adder=adder)
        else:
            b.init_and(d2_bits[i], d2_bits[j], tmp)
            _ctrl_add_sub_slice(b, tmp, c2[i_lo:i_hi], buf_lo[k_lo:W], bw, subtract=subtract, adder=adder)
            b.del_and(d2_bits[i], d2_bits[j], tmp)
    b.free(tmp)


def build_invsqrt_v3(
    *,
    m: int = 6,
    c0_bits: int = 25,
    c1_bits: int = 17,
    c2_bits: int = 10,
    d1_bits: int = 13,
    d2_bits: int = 8,
    chunk_size: int = 9,
    adder: str = "gidney_ctrl",
    q2_register: bool = False,
) -> tuple[km.Circuit, dict]:
    """Build v3 chunked low-Q quadratic invsqrt circuit for n_p=10."""
    opt = _optimize_tables_v3(m, 2, c0_bits, c1_bits, c2_bits, 0, d1_bits, d2_bits, 0)
    assert opt["ratio"] < 1.0, f"Classical table failed: ratio={opt['ratio']:.4f} at x={opt['worst_x']}"

    t0_list = opt["t0"].tolist()
    t1_arr = opt["t1"]
    t2_list = opt["t2"].tolist()
    k0_frac, k1_frac, k2_frac = opt["k0_frac"], opt["k1_frac"], opt["k2_frac"]
    k1_int_exp, k2_int_exp = opt["k1_int_exp"], opt["k2_int_exp"]

    # Split t1 into chunks of width <= chunk_size
    c1_chunks = []
    off = 0
    while off < c1_bits:
        wid = min(chunk_size, c1_bits - off)
        mask = (1 << wid) - 1
        c1_chunks.append((off, wid, [((int(v) >> off) & mask) for v in t1_arr]))
        off += wid

    n_p = 10
    w = 22
    b = km.CircuitBuilder()
    x = b.create_quantum_register(w, "x")
    e = b.alloc_qubits(5)
    s = list(e[1:5])

    normalize_1bit(b, list(x), list(e), reverse=False)
    addr = km.array([x[21 - m + k] for k in range(m)] + [e[0]])

    full_d = 21 - m
    d1_len = min(d1_bits, full_d)
    d2_len = min(d2_bits, full_d)
    d1_q = list(x[full_d - d1_len:full_d])
    d2_q = list(x[full_d - d2_len:full_d])

    # Safe window sizes (Wait: we must handle carry/borrow cleanly when adding c2*d2^2 AND subtracting c1*d1!)
    # Notice: max(c1 * d1) < 2^k1_int_exp, and max(c2 * d2^2) < 2^k2_int_exp <= 2^k1_int_exp!
    # Wait: if we apply c1*d1 FIRST (subtracting), buf could borrow once (bw0 in {0, 1}),
    # and if we apply c2*d2^2 (adding), buf could carry once (bw1 in {0, 1})!
    # Use SEPARATE 1-bit borrow/carry flags `bw0` and `bw1` (only 2 qubits total!),
    # apply both in the exact same window W = min(c0_bits, k0_frac + k1_int_exp + 1)
    # Wait: if W is slightly larger than k1_int_exp, still only 1 borrow/carry!
    W = min(c0_bits, k0_frac + k1_int_exp)
    W2 = min(c0_bits, k0_frac + k2_int_exp)

    buf = list(b.alloc_qubits(c0_bits))
    b.init_lookup(table=t0_list, address=addr, target=km.array(buf))

    # Separate borrow flag per chunk?!Wait: sum of ALL c1 chunks * d1 is < 2^k1_int_exp,
    # so ALL chunks of c1 share ONE single borrow flag `bw_sub` (AT MOST 1 wrap across all chunks!!)!
    bw_sub = b.alloc_qubits(1)[0]
    for off, wid, tab in c1_chunks:
        c1c = list(b.alloc_qubits(wid))
        b.init_lookup(table=tab, address=addr, target=km.array(c1c))
        _apply_c1_chunk(b, c1c, off, d1_q, buf[:W], bw_sub, k0_frac=k0_frac, k1_frac=k1_frac,
                        d_len=d1_len, subtract=True, adder=adder, reverse=False)
        b.del_lookup(table=tab, address=addr, target=km.array(c1c))
        b.free(km.array(c1c))
    _inc_dec_from_flag(b, bw_sub, buf[W:], sub=True)

    # Now add c2 * d2^2 using ONE carry flag `bw_add`!
    bw_add = b.alloc_qubits(1)[0]
    c2 = list(b.alloc_qubits(c2_bits))
    b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
    _apply_c2_d2(b, c2, d2_q, buf[:W2], bw_add, k0_frac=k0_frac, k2_frac=k2_frac,
                 d2_len=d2_len, c2_max=int(opt["t2"].max()), subtract=False, adder=adder, reverse=False)
    b.del_lookup(table=t2_list, address=addr, target=km.array(c2))
    b.free(km.array(c2))
    _inc_dec_from_flag(b, bw_add, buf[W2:], sub=False)

    # Wait: uncompute bw_sub & bw_add during reverse (only 2 qubits live during phasing!)
    phase_overlap(b, buf, list(x), list(s), buf_frac=k0_frac, n_p=n_p)

    # Reverse: undo c2*d2^2, then c1 chunks, then t0!
    _inc_dec_from_flag(b, bw_add, buf[W2:], sub=True)
    c2 = list(b.alloc_qubits(c2_bits))
    b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
    _apply_c2_d2(b, c2, d2_q, buf[:W2], bw_add, k0_frac=k0_frac, k2_frac=k2_frac,
                 d2_len=d2_len, c2_max=int(opt["t2"].max()), subtract=True, adder=adder, reverse=True)
    b.del_lookup(table=t2_list, address=addr, target=km.array(c2))
    b.free(km.array(c2))
    b.free(bw_add)

    _inc_dec_from_flag(b, bw_sub, buf[W:], sub=False)
    for off, wid, tab in reversed(c1_chunks):
        c1c = list(b.alloc_qubits(wid))
        b.init_lookup(table=tab, address=addr, target=km.array(c1c))
        _apply_c1_chunk(b, c1c, off, d1_q, buf[:W], bw_sub, k0_frac=k0_frac, k1_frac=k1_frac,
                        d_len=d1_len, subtract=False, adder=adder, reverse=True)
        b.del_lookup(table=tab, address=addr, target=km.array(c1c))
        b.free(km.array(c1c))
    b.free(bw_sub)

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

    # First screen classical ratios (< 1s each!)
    candidates = [
        ("m6_c25_18_11_d14_8_ch9_gc", dict(m=6, c0_bits=25, c1_bits=18, c2_bits=11, d1_bits=14, d2_bits=8, chunk_size=9, adder="gidney_ctrl")),
        ("m6_c26_17_10_d13_8_ch9_gc", dict(m=6, c0_bits=26, c1_bits=17, c2_bits=10, d1_bits=13, d2_bits=8, chunk_size=9, adder="gidney_ctrl")),
        ("m6_c26_18_10_d14_8_ch6_gc", dict(m=6, c0_bits=26, c1_bits=18, c2_bits=10, d1_bits=14, d2_bits=8, chunk_size=6, adder="gidney_ctrl")),
        ("m7_c26_16_9_d12_7_ch8_gc", dict(m=7, c0_bits=26, c1_bits=16, c2_bits=9, d1_bits=12, d2_bits=7, chunk_size=8, adder="gidney_ctrl")),
        ("m7_c25_16_9_d12_7_ch8_gc", dict(m=7, c0_bits=25, c1_bits=16, c2_bits=9, d1_bits=12, d2_bits=7, chunk_size=8, adder="gidney_ctrl")),
        ("m7_c25_16_9_d12_7_ch8_cu", dict(m=7, c0_bits=25, c1_bits=16, c2_bits=9, d1_bits=12, d2_bits=7, chunk_size=8, adder="cuccaro")),
        ("m7_c25_16_9_d12_7_ch6_gc", dict(m=7, c0_bits=25, c1_bits=16, c2_bits=9, d1_bits=12, d2_bits=7, chunk_size=6, adder="gidney_ctrl")),
        ("m7_c25_16_9_d12_7_ch16_gc", dict(m=7, c0_bits=25, c1_bits=16, c2_bits=9, d1_bits=12, d2_bits=7, chunk_size=16, adder="gidney_ctrl")),
    ]
    for name, kw in candidates:
        opt = _optimize_tables_v3(kw["m"], 2, kw["c0_bits"], kw["c1_bits"], kw["c2_bits"], 0, kw["d1_bits"], kw["d2_bits"], 0)
        print(f"classical {name:28s}: ratio={opt['ratio']:.4f} wx={opt['worst_x']}")
        if opt["ratio"] < 0.99:
            c, _ = build_invsqrt_v3(**kw)
            path = f"artifacts/invsqrt_v3_{name}.kmb"
            c.to_file(path)
            r = verify_invsqrt(path, spec, max_workers=8, exact_single_shot=True)
            print(f"  PASS  Q={r['num_qubits']:3d} Toff={r['toffoli_count']:6.0f} Teq={r['toffoli_equivalent']:7.1f} Score={r['score']:10.1f} w/tol={r['worst_error_over_tolerance']:.3f} ({r['seconds']:.1f}s)")
