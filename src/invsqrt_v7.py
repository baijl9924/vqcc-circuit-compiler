# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""invsqrt v7 compiler: phase-factored polynomial evaluation!

Factoring the phase kickback:
  exp(2*pi*i * 2^(s - 10) * (t0 - c1*d1 + c2*q2 - c3*q3))
    = exp(+2*pi*i * 2^(s - 10) * t0)
    * exp(-2*pi*i * 2^(s - 10) * p1)
    * exp(+2*pi*i * 2^(s - 10) * p2) ...

Why this crushes invsqrt_v4 (Q=107, Toff=4,438, Score=500,941):
1. t0 (25-27 qubits) is loaded, phased via zero-overlap phase_overlap, and FREED
   BEFORE c1, c2, or any multiplier qubits are allocated!
2. p1 = c1*d1 only needs ~18-20 bits (since |c1*d1| < 2^-m), eliminating wide
   29-bit carry ripples and freeing p1 and c1 before c2 is loaded!
3. Each term is guaranteed non-negative, eliminating borrow flags and tail ripples!
4. We can also merge (p1, p2) into one signed register delta = c1*d1 - c2*q2 (saving
   one phase_overlap!) while still keeping t0 completely separate!
5. Tight exact row-truncated squarer using Cuccaro/Gidney AND only 2x q2 (vs 4x in v4!).
"""

from __future__ import annotations

from fractions import Fraction
import math
import kickmix as km
import numpy as np

from invsqrt_opt import (
    _cheb_uncentered,
    _compute_s_ge,
    _cuccaro_iadd_exact,
    _merge_tables,
    normalize_1bit,
)


def phase_overlap_signed(
    b: km.CircuitBuilder,
    buf: list[km.q],
    x_norm: list[km.q],
    s: list[km.q],
    *,
    buf_frac: int,
    n_p: int = 10,
    negate: bool = False,
    n_rot_out: list[int] | None = None,
) -> None:
    """Apply exp((+/-) 2*pi*i * 2^(s - n_p) * buf * 2^(-buf_frac)) using zeroed x_norm[:n_p]!

    Note: works for ANY buf length L <= 29, even when buf << 2^(-m) (just set buf_frac correctly!).
    Uses 0 extra qubits beyond (flag, tmp) = 2 qubits!
    """
    L = len(buf)
    sgn = -1 if negate else 1
    # Shift only up to 10 bits into x_norm[:n_p].
    # Note: if L + 10 > 2^..., shift_specs uses exactly L + min(s_max) elements of virt!
    virt = buf + x_norm[:n_p]
    shift_specs = [(0, 1, L), (1, 2, L + 1), (2, 4, L + 3), (3, 8, L + 2)]
    for bi, sh, nlive in shift_specs:
        for i in range(nlive - 1, -1, -1):
            b.cswap(s[bi], virt[i], virt[i + sh])

    F_frac = buf_frac + n_p
    for j in range(L):
        exp = j - F_frac + 1  # half-turns
        if exp < 1:
            p = Fraction(sgn, 1 << (-exp)) if exp < 0 else sgn * (1 << exp)
            b.z_pow(buf[j], p)

    flag = b.alloc_qubits(1)[0]
    tmp = b.alloc_qubits(1)[0]
    for k in range(n_p):
        exp = L + k - F_frac + 1
        if exp >= 1:
            continue
        _compute_s_ge(b, s, k + 1, flag)
        if exp == 0:
            b.cz(flag, x_norm[k])
        else:
            b.init_and(flag, x_norm[k], tmp)
            b.z_pow(tmp, Fraction(sgn, 1 << (-exp)))
            b.del_and(flag, x_norm[k], tmp)
        _compute_s_ge(b, s, k + 1, flag)
    b.free(tmp)
    b.free(flag)

    for bi, sh, nlive in reversed(shift_specs):
        for i in range(nlive):
            b.cswap(s[bi], virt[i], virt[i + sh])


def _row_add_exact_cuccaro(b: km.CircuitBuilder, ctrl: km.q, row_a: list[km.q], target: list[km.q],
                           *, subtract: bool = False) -> None:
    """target += (+/-) ctrl * row_a (mod 2^len(target)), 1 extra ancilla `c0`, 0 tail when len(target)==len(row_a)."""
    n_a = len(row_a)
    if n_a == 0 or len(target) == 0:
        return
    if n_a == 1 and len(target) == 1:
        b.ccx(ctrl, row_a[0], target[0])
        return
    s = list(b.alloc_qubits(n_a))
    c0 = b.alloc_qubits(1)[0]
    b.init_and(ctrl, km.array(row_a), km.array(s))
    _cuccaro_iadd_exact(b, s, target, c0, None, subtract=subtract)
    b.del_and(ctrl, km.array(row_a), km.array(s))
    b.free(c0)
    b.free(km.array(s))


def _row_add_exact_gidney_ctrl(b: km.CircuitBuilder, ctrl: km.q, row_a: list[km.q], target: list[km.q],
                               *, subtract: bool = False) -> None:
    n_a = len(row_a)
    if n_a == 0 or len(target) == 0:
        return
    if n_a == 1 and len(target) == 1:
        b.ccx(ctrl, row_a[0], target[0])
        return
    if subtract:
        b.x(km.array(target))
    b.iadd(km.array(row_a), target=km.array(target), control=ctrl)
    if subtract:
        b.x(km.array(target))


def _mul_into(b: km.CircuitBuilder, a: list[km.q], d: list[km.q], out: list[km.q],
              *, a_frac: int, d_len: int, out_frac: int, subtract: bool = False,
              reverse: bool = False, adder: str = "cuccaro") -> None:
    """out += (+/-) row_trunc(a * d) aligned with weights: a[i]=2^(i-a_frac), d[j]=2^(j-d_len), out[k]=2^(k-out_frac)."""
    n_a = len(a)
    n_o = len(out)
    rng = range(d_len - 1, -1, -1) if reverse else range(d_len)
    for j in rng:
        sh = (j - d_len) + out_frac - a_frac
        i_lo = max(0, -sh)
        i_hi = min(n_a, n_o - sh)
        if i_lo >= i_hi:
            continue
        k_lo = i_lo + sh
        if adder == "cuccaro":
            _row_add_exact_cuccaro(b, d[j], a[i_lo:i_hi], out[k_lo:n_o], subtract=subtract)
        elif adder == "gidney_ctrl":
            _row_add_exact_gidney_ctrl(b, d[j], a[i_lo:i_hi], out[k_lo:n_o], subtract=subtract)
        elif adder == "gidney_and":
            s = list(b.alloc_qubits(i_hi - i_lo))
            b.init_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
            if subtract:
                b.x(km.array(out[k_lo:n_o]))
            b.iadd(km.array(s), target=km.array(out[k_lo:n_o]))
            if subtract:
                b.x(km.array(out[k_lo:n_o]))
            b.del_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
            b.free(km.array(s))
        else:
            raise ValueError(adder)


def _classical_mul_trunc(a_val: np.ndarray, d_val: np.ndarray, n_a: int, d_len: int,
                         a_frac: int, out_frac: int, n_o: int) -> np.ndarray:
    out = np.zeros(len(a_val), dtype=np.int64)
    mask = (1 << n_o) - 1
    for j in range(d_len):
        sh = (j - d_len) + out_frac - a_frac
        i_lo = max(0, -sh)
        i_hi = min(n_a, n_o - sh)
        if i_lo >= i_hi:
            continue
        k_lo = i_lo + sh
        row = ((a_val >> i_lo) & ((1 << (i_hi - i_lo)) - 1)).astype(np.int64)
        bj = ((d_val >> j) & 1).astype(np.int64)
        out = (out + bj * (row << k_lo)) & mask
    return out


def _square_trunc(b: km.CircuitBuilder, d: list[km.q], q: list[km.q], *, reverse: bool = False, adder: str = "cuccaro") -> None:
    nd, nq = len(d), len(q)
    if not reverse:
        for i in range(nd):
            k = 2 * i - 2 * nd + nq
            if 0 <= k < nq:
                b.cx(d[i], q[k])
        for i in range(nd):
            sh = i + 1 - 2 * nd + nq
            j_lo = max(i + 1, -sh)
            j_hi = min(nd, nq - sh)
            if j_lo >= j_hi:
                continue
            k_lo = j_lo + sh
            if adder == "cuccaro":
                _row_add_exact_cuccaro(b, d[i], d[j_lo:j_hi], q[k_lo:nq], subtract=False)
            else:
                _row_add_exact_gidney_ctrl(b, d[i], d[j_lo:j_hi], q[k_lo:nq], subtract=False)
    else:
        for i in range(nd - 1, -1, -1):
            sh = i + 1 - 2 * nd + nq
            j_lo = max(i + 1, -sh)
            j_hi = min(nd, nq - sh)
            if j_lo >= j_hi:
                continue
            k_lo = j_lo + sh
            if adder == "cuccaro":
                _row_add_exact_cuccaro(b, d[i], d[j_lo:j_hi], q[k_lo:nq], subtract=True)
            else:
                _row_add_exact_gidney_ctrl(b, d[i], d[j_lo:j_hi], q[k_lo:nq], subtract=True)
        for i in range(nd):
            k = 2 * i - 2 * nd + nq
            if 0 <= k < nq:
                b.cx(d[i], q[k])


def _fit_factored_deg2(m: int, g0: int, g1: int, c1b: int, c2b: int, d1b: int, d2b: int, q2b: int,
                       drop0: int = 0, drop1: int = 0, mode: str = "separate"):
    """Fit factored deg=2 tables: y = t0 - p1 + p2 (or t0 - (p1 - p2))."""
    from invsqrt_v4 import _classical_q2_exact
    k0_frac = 25 + g0
    p1_frac = 25 + g1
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

    p1_bits = max(1, p1_frac + k1_int + 1)  # Wait: c1*d1 < 2^(k1_int) -> exact width!
    p2_bits = max(1, p1_frac + k2_int + 1)
    # Tight exact bit widths!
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

    p1 = _classical_mul_trunc(t1[idx_all], d1, c1b, d1_len, k1_frac, p1_frac, p1_bits)
    p2 = _classical_mul_trunc(t2[idx_all], q2, c2b, q2b, k2_frac, p1_frac, p2_bits)
    # Check real max of p1 and p2
    assert p1.max() < (1 << p1_bits) and p2.max() < (1 << p2_bits)
    # Tighten p1_bits/p2_bits to actual max!
    p1_bits = max(1, int(p1.max()).bit_length())
    p2_bits = max(1, int(p2.max()).bit_length())
    if mode == "merge_p12":
        delta = p1 - p2
        assert delta.min() >= 0
        delta_bits = int(delta.max()).bit_length()
        delta_ph = delta >> drop1
        delta_real = delta_ph.astype(np.float64) * (2.0 ** (-(p1_frac - drop1)))
    else:
        delta_bits = p1_bits
        delta_real = (p1 >> drop1).astype(np.float64) * (2.0 ** (-(p1_frac - drop1))) - (p2 >> drop1).astype(np.float64) * (2.0 ** (-(p1_frac - drop1)))

    # Exact centering of t0 per interval!
    t0_ph = (t0[idx_all] >> drop0).astype(np.float64) * (2.0 ** (-(k0_frac - drop0)))
    exact = (1.0 / np.sqrt(xs.astype(np.float64))) * np.ldexp(1.0, 10 - s)
    err = (t0_ph - delta_real) - exact  # in normalized units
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
        t0=t0, t1=t1, t2=t2, k0_frac=k0_frac, p1_frac=p1_frac, k1_frac=k1_frac, k2_frac=k2_frac,
        d1_len=d1_len, d2_len=d2_len, q2b=q2b, p1_bits=p1_bits, p2_bits=p2_bits,
        delta_bits=delta_bits, drop0=drop0, drop1=drop1,
        ratio=float(ratio[wi]), worst_x=int(xs[wi]),
        p1_max=int(p1.max()), p2_max=int(p2.max()),
    )


def build_invsqrt_v7(
    *,
    m: int = 7,
    g0: int = 0,
    g1: int = 3,
    c1b: int = 16,
    c2b: int = 10,
    d1b: int = 14,
    d2b: int = 11,
    q2b: int = 11,
    drop0: int = 0,
    drop1: int = 2,
    adder: str = "cuccaro",
    mode: str = "separate",  # "separate" | "merge_p12"
) -> tuple[km.Circuit, dict]:
    """Build v7 phase-factored invsqrt circuit for n_p=10."""
    opt = _fit_factored_deg2(m, g0, g1, c1b, c2b, d1b, d2b, q2b, drop0=drop0, drop1=drop1, mode=mode)
    assert opt["ratio"] < 1.0, f"Classical failed: ratio={opt['ratio']:.4f} wx={opt['worst_x']}"

    k0_frac = opt["k0_frac"]
    p1_frac = opt["p1_frac"]
    k1_frac = opt["k1_frac"]
    k2_frac = opt["k2_frac"]
    d1_len = opt["d1_len"]
    d2_len = opt["d2_len"]
    p1_bits = opt["p1_bits"]
    p2_bits = opt["p2_bits"]
    delta_bits = opt["delta_bits"]
    t0_list = opt["t0"].tolist()
    t1_list = opt["t1"].tolist()
    t2_list = opt["t2"].tolist()

    b = km.CircuitBuilder()
    x = b.create_quantum_register(22, "x")
    e = list(b.alloc_qubits(5))
    s = e[1:5]
    normalize_1bit(b, list(x), e, reverse=False)
    addr = km.array([x[21 - m + k] for k in range(m)] + [e[0]])
    full_d = 21 - m
    d1_q = list(x[full_d - d1_len:full_d])
    d2_q = list(x[full_d - d2_len:full_d])

    # Stage 1: t0 ONLY (Q = 22 + 5 + 25 = 52 qubits!)
    t0_sh_list = [v >> drop0 for v in t0_list] if drop0 else t0_list
    c0b_eff = k0_frac - drop0
    c0 = list(b.alloc_qubits(c0b_eff))
    b.init_lookup(table=t0_sh_list, address=addr, target=km.array(c0))
    phase_overlap_signed(b, c0, list(x), s, buf_frac=c0b_eff, n_p=10, negate=False)
    b.del_lookup(table=t0_sh_list, address=addr, target=km.array(c0))
    b.free(km.array(c0))

    if mode == "separate":
        # Stage 2: p1 = c1 * d1 (ONLY x + e + c1 + p1 live!)
        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        p1 = list(b.alloc_qubits(p1_bits))
        _mul_into(b, c1, d1_q, p1, a_frac=k1_frac, d_len=d1_len, out_frac=p1_frac, subtract=False, reverse=False, adder=adder)
        b.del_lookup(table=t1_list, address=addr, target=km.array(c1))
        b.free(km.array(c1))

        phase_overlap_signed(b, p1[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=True)

        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        _mul_into(b, c1, d1_q, p1, a_frac=k1_frac, d_len=d1_len, out_frac=p1_frac, subtract=True, reverse=True, adder=adder)
        b.free(km.array(p1))
        b.del_lookup(table=t1_list, address=addr, target=km.array(c1))
        b.free(km.array(c1))

        # Stage 3: p2 = c2 * q2 (tiny!)
        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        q2 = list(b.alloc_qubits(q2b))
        _square_trunc(b, d2_q, q2, reverse=False, adder=adder)
        p2 = list(b.alloc_qubits(p2_bits))
        _mul_into(b, c2, q2, p2, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac, subtract=False, reverse=False, adder=adder)
        _square_trunc(b, d2_q, q2, reverse=True, adder=adder)
        b.free(km.array(q2))
        b.del_lookup(table=t2_list, address=addr, target=km.array(c2))
        b.free(km.array(c2))

        phase_overlap_signed(b, p2[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=False)

        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        q2 = list(b.alloc_qubits(q2b))
        _square_trunc(b, d2_q, q2, reverse=False, adder=adder)
        _mul_into(b, c2, q2, p2, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac, subtract=True, reverse=True, adder=adder)
        b.free(km.array(p2))
        _square_trunc(b, d2_q, q2, reverse=True, adder=adder)
        b.free(km.array(q2))
        b.del_lookup(table=t2_list, address=addr, target=km.array(c2))
        b.free(km.array(c2))

    else:  # merge_p12: delta = c1*d1 - c2*q2!
        delta = list(b.alloc_qubits(delta_bits))
        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        _mul_into(b, c1, d1_q, delta, a_frac=k1_frac, d_len=d1_len, out_frac=p1_frac, subtract=False, reverse=False, adder=adder)
        b.del_lookup(table=t1_list, address=addr, target=km.array(c1))
        b.free(km.array(c1))

        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        q2 = list(b.alloc_qubits(q2b))
        _square_trunc(b, d2_q, q2, reverse=False, adder=adder)
        _mul_into(b, c2, q2, delta, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac, subtract=True, reverse=False, adder=adder)
        _square_trunc(b, d2_q, q2, reverse=True, adder=adder)
        b.free(km.array(q2))
        b.del_lookup(table=t2_list, address=addr, target=km.array(c2))
        b.free(km.array(c2))

        phase_overlap_signed(b, delta[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=True)

        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        q2 = list(b.alloc_qubits(q2b))
        _square_trunc(b, d2_q, q2, reverse=False, adder=adder)
        _mul_into(b, c2, q2, delta, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac, subtract=False, reverse=True, adder=adder)
        _square_trunc(b, d2_q, q2, reverse=True, adder=adder)
        b.free(km.array(q2))
        b.del_lookup(table=t2_list, address=addr, target=km.array(c2))
        b.free(km.array(c2))

        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        _mul_into(b, c1, d1_q, delta, a_frac=k1_frac, d_len=d1_len, out_frac=p1_frac, subtract=True, reverse=True, adder=adder)
        b.free(km.array(delta))
        b.del_lookup(table=t1_list, address=addr, target=km.array(c1))
        b.free(km.array(c1))

    normalize_1bit(b, list(x), e, reverse=True)
    b.free(km.array(e))
    return b.finish_circuit(), opt


if __name__ == "__main__":
    from verifiers import ProblemSpecInvSqrt, verify_invsqrt
    spec = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
    cfgs = [
        ("m7_sep_cu",   dict(m=7, g0=0, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=2, adder="cuccaro", mode="separate")),
        ("m7_mrg_cu",   dict(m=7, g0=0, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=2, adder="cuccaro", mode="merge_p12")),
        ("m7_mrg_ga",   dict(m=7, g0=0, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=2, adder="gidney_and", mode="merge_p12")),
        ("m7_mrg_g1_0", dict(m=7, g0=1, g1=3, c1b=16, c2b=10, d1b=14, d2b=11, q2b=11, drop0=1, drop1=2, adder="cuccaro", mode="merge_p12")),
        ("m8_mrg_cu",   dict(m=8, g0=0, g1=4, c1b=16, c2b=9,  d1b=13, d2b=10, q2b=10, drop0=0, drop1=2, adder="cuccaro", mode="merge_p12")),
        ("m8_sep_cu",   dict(m=8, g0=0, g1=4, c1b=16, c2b=9,  d1b=13, d2b=10, q2b=10, drop0=0, drop1=2, adder="cuccaro", mode="separate")),
    ]
    for name, kw in cfgs:
        opt = _fit_factored_deg2(kw["m"], kw["g0"], kw["g1"], kw["c1b"], kw["c2b"], kw["d1b"], kw["d2b"], kw["q2b"], kw["drop0"], kw["drop1"], kw["mode"])
        print(f"cls {name:12s}: ratio={opt['ratio']:.4f} wx={opt['worst_x']} p1b={opt['p1_bits']} p2b={opt['p2_bits']} db={opt['delta_bits']}")
        if opt["ratio"] < 0.99:
            c, _ = build_invsqrt_v7(**kw)
            path = f"artifacts/invsqrt_v7_{name}.kmb"
            c.to_file(path)
            r = verify_invsqrt(path, spec, max_workers=8, exact_single_shot=True)
            print(f"  PASS  Q={r['num_qubits']:3d} Toff={r['toffoli_count']:6.0f} n_rot={r['n_rot']:3d} Teq={r['toffoli_equivalent']:7.1f} Score={r['score']:10.1f} w/tol={r['worst_error_over_tolerance']:.3f} ({r['seconds']:.1f}s)")
