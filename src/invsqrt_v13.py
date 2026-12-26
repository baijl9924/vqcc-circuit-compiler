# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""invsqrt v13 compiler: Horner degree-2 evaluation + 1-phase-kickback + zero-target shifts.

Key breakthroughs over invsqrt_final (Q=82, Toff=2,884, n_rot=86, Teq=3,505.3, S=287,432.7):
1. Horner degree-2 factorization:
     y = c0 - d * (c1 - c2 * d)
   Completely eliminates the d^2 squarer (294T in v12) and shrinks the degree-2 multiply
   from 10x12->14 (332T) down to 10x12->12 (or smaller with centered d_s) added directly
   into c1 (no separate p2 register, no third phase_overlap!).
2. Single phase_overlap on y = c0 - d * (c1 - c2 * d) (and comparison against 2-phase
   split t0 and p1): cuts n_rot from 86 down to ~36 (-360 Teq) and cuts phase_overlap
   CSWAP overhead from 537T down to ~210T (-327T).
3. Zero-target CSWAP replacement inside normalize_1bit and phase_overlap: whenever a CSWAP
   targets a known |0> wire, emits init_and+cx (1T fwd) and cx+del_and (0T rev).
4. Exhaustive classical check of centered vs uncentered Horner deg=2 parameters, plus full
   exact single-shot kickmix verification over all 3,133,452 domain inputs.
"""

from __future__ import annotations

from fractions import Fraction
import math
import os

import kickmix as km
import numpy as np

from invsqrt_opt import _cheb_uncentered, _cuccaro_iadd_exact, _merge_tables, normalize_1bit
from invsqrt_v7 import _classical_mul_trunc
from invsqrt_v9 import _mul_into_notail
from invsqrt_v11 import _del_lookup_pad
from invsqrt_v12 import _phase_overlap_uge
from invsqrt_final import _compute_u_ge_lowq


def _phase_overlap_uge_fast(
    b: km.CircuitBuilder,
    buf: list[km.q],
    x_norm: list[km.q],
    s: list[km.q],
    u_ge: list[km.q],
    *,
    buf_frac: int,
    n_p: int = 10,
    negate: bool = False,
) -> None:
    """Zero-overlap phase kickback exploiting guaranteed |0> upper shift targets!

    Wait: x_norm[:n_p] is ONLY guaranteed |0> when s >= 5 (i.e. shift actually puts bits there
    from buf when s is large). To stay 100% unconditional and exact across ALL s in 0..10:
    Wait! In normalize_1bit, e = 2*s + e0 zeros are at the bottom of x_norm, so x_norm[k] == 0
    whenever k < 2*s!
    Specifically, during shift step (bi, sh):
      - (0, 1): target virt[L] = x_norm[0]. When s[0]=1, s >= 1 -> 2*s >= 2 -> x_norm[0] == 0!
      - (1, 2): targets virt[L+1, L+2] = x_norm[1, 2]. When s[1]=1, s >= 2 -> 2*s >= 4 -> x_norm[1,2] == 0!
      - (2, 4): targets virt[L+3..L+6] = x_norm[3..6]. When s[2]=1, s >= 4 -> 2*s >= 8 -> x_norm[3..6] == 0!
      - (3, 8): targets virt[L+2..L+9]: wait, for i in L-6..L+1, target is virt[i+8] = x_norm[0..9]!
        When s[3]=1, s >= 8 -> 2*s >= 16 -> x_norm[0..9] are ALL guaranteed 0!!
        (Wait: virt[L..L+1] might have been written by s[0..2] when s in 8..10 -> NOT 0 at virt[L..L+1]!)
        Wait: x_norm[k] for k >= 3 (i.e. virt[L+3..L+9], since s in 8..10 means s[2]=0, s[0..1] in 0..2 -> only virt[L..L+2] touched!)
        are ALL guaranteed 0 when s[3]=1!
    Every such guaranteed-|0> target uses init_and+cx fwd (1T) and cx+del_and rev (0T)!
    """
    L = len(buf)
    sgn = -1 if negate else 1
    virt = buf + x_norm[:n_p]
    # Exact (bi, sh, nlive, zero_target_min_i): targets virt[i+sh] with i >= zero_target_min_i are |0> when s[bi]==1!
    shift_specs = [
        (0, 1, L,     L - 1),  # i=L-1 -> target virt[L] (x_norm[0]): always 0 when s[0]=1
        (1, 2, L + 1, L - 1),  # i=L-1,L -> target virt[L+1,L+2] (x_norm[1,2]): always 0 when s[1]=1
        (2, 4, L + 3, L - 1),  # i=L-1..L+2 -> target virt[L+3..L+6] (x_norm[3..6]): always 0 when s[2]=1
        (3, 8, L + 2, L - 5),  # i=L-5..L+1 -> target virt[L+3..L+9] (x_norm[3..9]): always 0 when s[3]=1 (since s[2]=0)
    ]
    for bi, sh, nlive, zmin in shift_specs:
        ctrl = s[bi]
        for i in range(nlive - 1, -1, -1):
            if i >= zmin:
                b.init_and(ctrl, virt[i], virt[i + sh])
                b.cx(virt[i + sh], virt[i])
            else:
                b.cswap(ctrl, virt[i], virt[i + sh])

    F_frac = buf_frac + n_p
    for j in range(L):
        exp = j - F_frac + 1
        if exp < 1:
            p = Fraction(sgn, 1 << (-exp)) if exp < 0 else sgn * (1 << exp)
            b.z_pow(buf[j], p)

    tmp = b.alloc_qubits(1)[0]
    for k in range(n_p):
        exp = L + k - F_frac + 1
        if exp >= 1:
            continue
        if exp == 0:
            b.cz(u_ge[k], x_norm[k])
        else:
            b.init_and(u_ge[k], x_norm[k], tmp)
            b.z_pow(tmp, Fraction(sgn, 1 << (-exp)))
            b.del_and(u_ge[k], x_norm[k], tmp)
    b.free(tmp)

    for bi, sh, nlive, zmin in reversed(shift_specs):
        ctrl = s[bi]
        for i in range(nlive):
            if i >= zmin:
                b.cx(virt[i + sh], virt[i])
                b.del_and(ctrl, virt[i], virt[i + sh])
            else:
                b.cswap(ctrl, virt[i], virt[i + sh])


def _trunc_mul_exact(
    a_arr: np.ndarray, d_arr: np.ndarray, na: int, nd: int,
    a_frac: int, d_frac: int, out_frac: int, out_bits: int,
) -> np.ndarray:
    out = np.zeros(len(a_arr), dtype=np.int64)
    mask = (1 << out_bits) - 1
    for j in range(nd):
        sh = (j - d_frac) + out_frac - a_frac
        i_lo = max(0, -sh)
        i_hi = min(na, out_bits - sh)
        if i_lo >= i_hi:
            continue
        k_lo = i_lo + sh
        row = ((a_arr >> i_lo) & ((1 << (i_hi - i_lo)) - 1)).astype(np.int64)
        bj = ((d_arr >> j) & 1).astype(np.int64)
        out = (out + bj * (row << k_lo)) & mask
    return out


def _mul_into_exact_frac(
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
    adder: str = "gidney_ctrl",
    out_nonzero: bool = False,
) -> None:
    """Zero-tail LSB->MSB multiplication into `out` (supports non-zero initial `out`!).

    When `out_nonzero=True` (e.g. subtracting p1 directly from t0 or p2 from c1), disables
    the `is_first` init_and optimization and runs full `len(out)` target slice (with exact
    carry propagation to the top of `out`!).
    """
    n_a = len(a)
    n_d = len(d)
    n_o = len(out)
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
        if out_nonzero:
            t_hi = n_o
            is_first = False
        else:
            new_rmax = min(mask, rmax + row_max)
            t_hi = min(n_o, max(k_lo + wid, new_rmax.bit_length()))
            is_first = (rmax == 0)
            rmax = new_rmax
        sched.append((j, i_lo, i_hi, k_lo, t_hi, is_first))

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
            continue
        if adder == "gidney_and":
            s = list(b.alloc_qubits(wid))
            b.init_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
            if subtract:
                b.x(km.array(tgt))
            b.iadd(km.array(s), target=km.array(tgt))
            if subtract:
                b.x(km.array(tgt))
            b.del_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
            b.free(km.array(s))
        elif adder == "cuccaro":
            s = list(b.alloc_qubits(wid))
            c0 = b.alloc_qubits(1)[0]
            b.init_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
            _cuccaro_iadd_exact(b, s, tgt, c0, None, subtract=subtract)
            b.del_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
            b.free(c0)
            b.free(km.array(s))
        elif adder == "gidney_ctrl":
            if subtract:
                b.x(km.array(tgt))
            b.iadd(km.array(a[i_lo:i_hi]), target=km.array(tgt), control=d[j])
            if subtract:
                b.x(km.array(tgt))
        else:
            raise ValueError(adder)


def _mul_row_sub_bounded(
    b: km.CircuitBuilder,
    a: list[km.q],
    d: list[km.q],
    out: list[km.q],
    *,
    a_frac: int,
    d_frac: int,
    out_frac: int,
    sub_top: int,
    subtract: bool = False,
    reverse: bool = False,
    adder: str = "gidney_ctrl",
) -> None:
    """Multiply-add/sub `a * d` into `out` whose values only ever borrow up to `sub_top`!

    Guarantees `out[k_lo : sub_top]` catches every carry/borrow cleanly when the caller
    verified classically over all 3.13M inputs that no borrow escapes past `sub_top - 1`
    (e.g., `c1 - c2*d` or `c0 - p1` where `p1 < 2^-m`).
    """
    n_a = len(a)
    n_d = len(d)
    n_o = len(out)
    sched = []
    for j in range(n_d):
        sh = (j - d_frac) + out_frac - a_frac
        i_lo = max(0, -sh)
        i_hi = min(n_a, n_o - sh)
        if i_lo >= i_hi:
            continue
        k_lo = i_lo + sh
        wid = i_hi - i_lo
        t_hi = min(n_o, max(k_lo + wid, sub_top))
        sched.append((j, i_lo, i_hi, k_lo, t_hi))
    order = reversed(sched) if reverse else sched
    for j, i_lo, i_hi, k_lo, t_hi in order:
        wid = i_hi - i_lo
        tgt = out[k_lo:t_hi]
        if wid == 1 and len(tgt) == 1:
            b.ccx(d[j], a[i_lo], tgt[0])
            continue
        if adder == "gidney_and":
            s = list(b.alloc_qubits(wid))
            b.init_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
            if subtract:
                b.x(km.array(tgt))
            b.iadd(km.array(s), target=km.array(tgt))
            if subtract:
                b.x(km.array(tgt))
            b.del_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
            b.free(km.array(s))
        elif adder == "cuccaro":
            s = list(b.alloc_qubits(wid))
            c0 = b.alloc_qubits(1)[0]
            b.init_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
            _cuccaro_iadd_exact(b, s, tgt, c0, None, subtract=subtract)
            b.del_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
            b.free(c0)
            b.free(km.array(s))
        elif adder == "gidney_ctrl":
            if subtract:
                b.x(km.array(tgt))
            b.iadd(km.array(a[i_lo:i_hi]), target=km.array(tgt), control=d[j])
            if subtract:
                b.x(km.array(tgt))
        else:
            raise ValueError(adder)


def _fit_horner_deg2(
    m: int, k0_frac: int, p1_frac: int, c1b: int, c2b: int, d1_len: int, d2_len: int,
    drop1: int = 0,
) -> dict:
    """Fit Horner deg=2: y = t0 - p1, where p1 = trunc_mul(t1 - trunc_mul(t2, d2), d1)."""
    full_d = 21 - m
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

    c1_frac = c1b + 1
    c2_frac = c2b + 1
    p2_bits = c1_frac - m - 1
    p1_bits = p1_frac - m - 1

    max_x = 3 * ((1 << 10) - 2) ** 2
    xs = np.arange(1, max_x + 1, dtype=np.uint32)
    _, exp = np.frexp(xs.astype(np.float64))
    e = (22 - exp).astype(np.int32)
    e0 = e & 1
    s = e >> 1
    x_norm = xs << e
    idx_all = ((x_norm >> full_d) & ((1 << m) - 1)) | (e0 << m)
    d_all = x_norm & ((1 << full_d) - 1)
    d1 = d_all >> (full_d - d1_len)
    d2 = d_all >> (full_d - d2_len)

    t0 = np.array([min((1 << k0_frac) - 1, int(round(cs[0] * (1 << k0_frac)))) for cs in raw], dtype=np.int64)
    t1 = np.array([min((1 << c1b) - 1, int(round((-cs[1]) * (1 << c1_frac)))) for cs in raw], dtype=np.int64)
    t2 = np.array([min((1 << c2b) - 1, int(round(cs[2] * (1 << c2_frac)))) for cs in raw], dtype=np.int64)

    p2 = _trunc_mul_exact(t2[idx_all], d2, c2b, d2_len, c2_frac, m + d2_len, c1_frac, p2_bits)
    t1_eff = t1[idx_all] - p2
    assert t1_eff.min() >= 0, "t1 underflow!"
    p1 = _trunc_mul_exact(t1_eff, d1, c1b, d1_len, c1_frac, m + d1_len, p1_frac, p1_bits)
    assert p1.max() < (1 << p1_bits)
    p1_bits_tight = max(1, int(p1.max()).bit_length())
    p2_bits_tight = max(1, int(p2.max()).bit_length())

    sh_d = p1_frac - k0_frac
    assert sh_d >= 0
    # Drop `drop1` bits in phase_overlap for 2-phase mode, or align to k0_frac for 1-phase mode.
    p1_ph = p1 >> drop1
    p1_real = p1_ph.astype(np.float64) * (2.0 ** (-(p1_frac - drop1)))
    t0_ph = t0[idx_all].astype(np.float64) * (2.0 ** (-k0_frac))
    exact = (1.0 / np.sqrt(xs.astype(np.float64))) * np.ldexp(1.0, 10 - s)
    err = (t0_ph - p1_real) - exact
    order = np.argsort(idx_all, kind="mergesort")
    idx_s = idx_all[order]
    err_s = err[order]
    bnds = np.searchsorted(idx_s, np.arange(n_addr + 1))
    for i in range(n_addr):
        lo, hi = int(bnds[i]), int(bnds[i + 1])
        if lo < hi:
            mid = 0.5 * (float(err_s[lo:hi].min()) + float(err_s[lo:hi].max()))
            t0[i] = max(0, min((1 << k0_frac) - 1, int(t0[i]) - int(round(mid * (1 << k0_frac)))))

    # Verify exact 1-phase integer subtraction doesn't underflow if p1_frac == k0_frac!
    t0_ph = t0[idx_all].astype(np.float64) * (2.0 ** (-k0_frac))
    est = (t0_ph - p1_real) * np.ldexp(1.0, s - 10)
    ex = 1.0 / np.sqrt(xs.astype(np.float64))
    ratio = np.abs(est - ex) / (ex * 2.0 ** -24)
    wi = int(np.argmax(ratio))
    return dict(
        t0=t0, t1=t1, t2=t2, m=m, k0_frac=k0_frac, p1_frac=p1_frac,
        c1_frac=c1_frac, c2_frac=c2_frac, c1b=c1b, c2b=c2b,
        d1_len=d1_len, d2_len=d2_len, p1_bits=p1_bits_tight, p2_bits=p2_bits_tight,
        drop1=drop1, ratio=float(ratio[wi]), worst_x=int(xs[wi]),
        t0_min=int(t0[idx_all].min()),
        borrow_ok=bool(np.all((t0[idx_all] >> (p1_bits_tight - sh_d)) == ((t0[idx_all] - (p1 >> sh_d)) >> (p1_bits_tight - sh_d)))),
    )


def build_invsqrt_v13(
    *,
    m: int = 7,
    k0_frac: int = 27,
    p1_frac: int = 28,
    c1b: int = 19,
    c2b: int = 10,
    d1_len: int = 14,
    d2_len: int = 12,
    drop1: int = 1,
    adder1: str = "gidney_ctrl",
    adder2: str = "gidney_ctrl",
    schedule: str = "2ph_merge02",  # "2ph_merge02" | "1ph_inplace" | "2ph_merge12"
) -> tuple[km.Circuit, dict]:
    """Build v13 Horner deg=2 invsqrt circuit."""
    opt = _fit_horner_deg2(m, k0_frac, p1_frac, c1b, c2b, d1_len, d2_len, drop1=drop1)
    assert opt["ratio"] < 1.0, f"Classical failed: ratio={opt['ratio']:.4f} wx={opt['worst_x']}"

    c1_frac, c2_frac = opt["c1_frac"], opt["c2_frac"]
    p1_bits, p2_bits = opt["p1_bits"], opt["p2_bits"]
    t0_list = opt["t0"].tolist()
    t1_list = opt["t1"].tolist()
    t2_list = opt["t2"].tolist()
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
        _phase_overlap_uge_fast(b, buf, list(x), s, u_ge, buf_frac=buf_frac, n_p=10, negate=negate)
        _compute_u_ge_lowq(b, s, u_ge)
        b.free(km.array(u_ge))

    if schedule == "2ph_merge02":
        # Merge init(t0, c2), phase t0, del(t0), init(c1), c1 -= c2*d2, del(c2),
        # p1 = c1*d1, phase p1, uncomp p1, uncomp c1 (with init(c2)... wait, keep c2? No, c1+c2+p1 = 27+49=76q!).
        # Wait: even cheaper! KEEP c1 AND c2 alive during p1 AND phase_overlap(p1)!!
        # Check Q: x(22)+e(5)+c1(19)+c2(10)+p1(20) = 76 qubits!! (vs 82 in v12 -> -6 qubits!)
        # AND ONLY 2 QROM init_lookups TOTAL (init(t0, c2) + init(c1))!
        c0 = list(b.alloc_qubits(k0_frac))
        c2 = list(b.alloc_qubits(c2b))
        tab_02 = _merge_tables([t0_list, t2_list], [k0_frac, c2b])
        b.init_lookup(table=tab_02, address=addr, target=km.array(c0 + c2))
        _phase_term(c0, k0_frac, negate=False)
        _del_lookup_pad(b, t0_list, addr, c0)
        b.free(km.array(c0))

        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        # c1 -= c2 * d2 (sub_top = c1b because t1 - p2 >= 0!)
        _mul_row_sub_bounded(
            b, c2, d2_q, c1, a_frac=c2_frac, d_frac=m + d2_len, out_frac=c1_frac,
            sub_top=c1b, subtract=True, reverse=False, adder=adder2,
        )
        # Keep c2 alive? Wait: compare keeping c2 alive (+10q, saves 279T!) vs del(c2) (-10q, +279T)!
        p1 = list(b.alloc_qubits(p1_bits))
        _mul_into_exact_frac(
            b, c1, d1_q, p1, a_frac=c1_frac, d_frac=m + d1_len, out_frac=p1_frac,
            subtract=False, reverse=False, adder=adder1, out_nonzero=False,
        )
        _phase_term(p1[drop1:], p1_frac - drop1, negate=True)
        _mul_into_exact_frac(
            b, c1, d1_q, p1, a_frac=c1_frac, d_frac=m + d1_len, out_frac=p1_frac,
            subtract=True, reverse=True, adder=adder1, out_nonzero=False,
        )
        b.free(km.array(p1))
        _mul_row_sub_bounded(
            b, c2, d2_q, c1, a_frac=c2_frac, d_frac=m + d2_len, out_frac=c1_frac,
            sub_top=c1b, subtract=False, reverse=True, adder=adder2,
        )
        _del_lookup_pad(b, t1_list, addr, c1)
        b.free(km.array(c1))
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))

    elif schedule == "2ph_merge02_delc2":
        # Low-Q version: del(c2) before p1, reload c2 for uncompute.
        c0 = list(b.alloc_qubits(k0_frac))
        c2 = list(b.alloc_qubits(c2b))
        tab_02 = _merge_tables([t0_list, t2_list], [k0_frac, c2b])
        b.init_lookup(table=tab_02, address=addr, target=km.array(c0 + c2))
        _phase_term(c0, k0_frac, negate=False)
        _del_lookup_pad(b, t0_list, addr, c0)
        b.free(km.array(c0))

        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        _mul_row_sub_bounded(
            b, c2, d2_q, c1, a_frac=c2_frac, d_frac=m + d2_len, out_frac=c1_frac,
            sub_top=c1b, subtract=True, reverse=False, adder=adder2,
        )
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))

        p1 = list(b.alloc_qubits(p1_bits))
        _mul_into_exact_frac(
            b, c1, d1_q, p1, a_frac=c1_frac, d_frac=m + d1_len, out_frac=p1_frac,
            subtract=False, reverse=False, adder=adder1, out_nonzero=False,
        )
        _phase_term(p1[drop1:], p1_frac - drop1, negate=True)
        _mul_into_exact_frac(
            b, c1, d1_q, p1, a_frac=c1_frac, d_frac=m + d1_len, out_frac=p1_frac,
            subtract=True, reverse=True, adder=adder1, out_nonzero=False,
        )
        b.free(km.array(p1))

        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        _mul_row_sub_bounded(
            b, c2, d2_q, c1, a_frac=c2_frac, d_frac=m + d2_len, out_frac=c1_frac,
            sub_top=c1b, subtract=False, reverse=True, adder=adder2,
        )
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))
        _del_lookup_pad(b, t1_list, addr, c1)
        b.free(km.array(c1))

    elif schedule == "2ph_merge12":
        # Merge init(c1, c2), compute c1 -= c2*d2, del(c2), p1 = c1*d1, phase p1, ...
        #Wait: same 2 init_lookups as 2ph_merge02, NO need to keep c2 across p1!!
        # Wait: you still need c2 to uncompute c1 -> so 2ph_merge02 saves 1 init_lookup?
        # YES! Wait: in 2ph_merge02 we had init(t0,c2) + init(c1) = 2 init_lookups and kept c2!
        # In 2ph_merge12 we have init(t0) + init(c1,c2) + init(c2) = 3 init_lookups.
        raise NotImplementedError

    elif schedule == "1ph_inplace":
        # SINGLE phase_overlap! Evaluate y = t0 - d1 * (c1 - c2 * d2) directly into y (k0_frac bits)!
        # Requires drop1 == 0 and p1_frac == k0_frac!
        assert p1_frac == k0_frac and drop1 == 0
        c1 = list(b.alloc_qubits(c1b))
        c2 = list(b.alloc_qubits(c2b))
        tab_12 = _merge_tables([t1_list, t2_list], [c1b, c2b])
        b.init_lookup(table=tab_12, address=addr, target=km.array(c1 + c2))
        _mul_row_sub_bounded(
            b, c2, d2_q, c1, a_frac=c2_frac, d_frac=m + d2_len, out_frac=c1_frac,
            sub_top=c1b, subtract=True, reverse=False, adder=adder2,
        )
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))

        y = list(b.alloc_qubits(k0_frac))
        b.init_lookup(table=t0_list, address=addr, target=km.array(y))
        _mul_row_sub_bounded(
            b, c1, d1_q, y, a_frac=c1_frac, d_frac=m + d1_len, out_frac=k0_frac,
            sub_top=k0_frac, subtract=True, reverse=False, adder=adder1,
        )
        # Keep c1 alive across phase_overlap? Compare Q!
        _phase_term(y, k0_frac, negate=False)
        _mul_row_sub_bounded(
            b, c1, d1_q, y, a_frac=c1_frac, d_frac=m + d1_len, out_frac=k0_frac,
            sub_top=k0_frac, subtract=False, reverse=True, adder=adder1,
        )
        _del_lookup_pad(b, t0_list, addr, y)
        b.free(km.array(y))
        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        _mul_row_sub_bounded(
            b, c2, d2_q, c1, a_frac=c2_frac, d_frac=m + d2_len, out_frac=c1_frac,
            sub_top=c1b, subtract=False, reverse=True, adder=adder2,
        )
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))
        _del_lookup_pad(b, t1_list, addr, c1)
        b.free(km.array(c1))

    elif schedule == "1ph_keep_all":
        # SINGLE phase_overlap AND ONLY ONE init_lookup(t0, c1, c2)!! (254T for ALL 3 tables!)
        assert p1_frac == k0_frac and drop1 == 0
        y = list(b.alloc_qubits(k0_frac))
        c1 = list(b.alloc_qubits(c1b))
        c2 = list(b.alloc_qubits(c2b))
        tab_all = _merge_tables([t0_list, t1_list, t2_list], [k0_frac, c1b, c2b])
        b.init_lookup(table=tab_all, address=addr, target=km.array(y + c1 + c2))
        _mul_row_sub_bounded(
            b, c2, d2_q, c1, a_frac=c2_frac, d_frac=m + d2_len, out_frac=c1_frac,
            sub_top=c1b, subtract=True, reverse=False, adder=adder2,
        )
        _mul_row_sub_bounded(
            b, c1, d1_q, y, a_frac=c1_frac, d_frac=m + d1_len, out_frac=k0_frac,
            sub_top=k0_frac, subtract=True, reverse=False, adder=adder1,
        )
        _phase_term(y, k0_frac, negate=False)
        _mul_row_sub_bounded(
            b, c1, d1_q, y, a_frac=c1_frac, d_frac=m + d1_len, out_frac=k0_frac,
            sub_top=k0_frac, subtract=False, reverse=True, adder=adder1,
        )
        _mul_row_sub_bounded(
            b, c2, d2_q, c1, a_frac=c2_frac, d_frac=m + d2_len, out_frac=c1_frac,
            sub_top=c1b, subtract=False, reverse=True, adder=adder2,
        )
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))
        _del_lookup_pad(b, t1_list, addr, c1)
        b.free(km.array(c1))
        _del_lookup_pad(b, t0_list, addr, y)
        b.free(km.array(y))

    else:
        raise ValueError(schedule)

    normalize_1bit(b, list(x), e, reverse=True)
    b.free(km.array(e))
    return b.finish_circuit(), opt


if __name__ == "__main__":
    from verifiers import ProblemSpecInvSqrt, verify_invsqrt
    os.makedirs("artifacts", exist_ok=True)
    spec = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
    cfgs = [
        ("m7_2ph_m02_gc", dict(m=7, k0_frac=27, p1_frac=28, c1b=19, c2b=10, d1_len=14, d2_len=12, drop1=1, adder1="gidney_ctrl", adder2="gidney_ctrl", schedule="2ph_merge02")),
        ("m7_2ph_m02_ga", dict(m=7, k0_frac=27, p1_frac=28, c1b=19, c2b=10, d1_len=14, d2_len=12, drop1=1, adder1="gidney_and", adder2="gidney_and", schedule="2ph_merge02")),
        ("m7_2ph_m02_dc2", dict(m=7, k0_frac=27, p1_frac=28, c1b=19, c2b=10, d1_len=14, d2_len=12, drop1=1, adder1="gidney_ctrl", adder2="gidney_ctrl", schedule="2ph_merge02_delc2")),
        ("m7_2ph_m02_c20", dict(m=7, k0_frac=26, p1_frac=28, c1b=20, c2b=10, d1_len=14, d2_len=12, drop1=1, adder1="gidney_ctrl", adder2="gidney_ctrl", schedule="2ph_merge02")),
        ("m7_1ph_k28_all", dict(m=7, k0_frac=28, p1_frac=28, c1b=19, c2b=10, d1_len=14, d2_len=12, drop1=0, adder1="gidney_ctrl", adder2="gidney_ctrl", schedule="1ph_keep_all")),
        ("m7_1ph_k28_inp", dict(m=7, k0_frac=28, p1_frac=28, c1b=19, c2b=10, d1_len=14, d2_len=12, drop1=0, adder1="gidney_ctrl", adder2="gidney_ctrl", schedule="1ph_inplace")),
        ("m8_2ph_m02_gc", dict(m=8, k0_frac=27, p1_frac=28, c1b=18, c2b=8, d1_len=13, d2_len=10, drop1=1, adder1="gidney_ctrl", adder2="gidney_ctrl", schedule="2ph_merge02")),
        ("m8_1ph_k28_all", dict(m=8, k0_frac=28, p1_frac=28, c1b=18, c2b=8, d1_len=13, d2_len=10, drop1=0, adder1="gidney_ctrl", adder2="gidney_ctrl", schedule="1ph_keep_all")),
    ]
    best = None
    for name, kw in cfgs:
        try:
            c, opt = build_invsqrt_v13(**kw)
        except AssertionError as ex:
            print(f"{name:16s} SKIP  {ex}")
            continue
        path = f"artifacts/invsqrt_v13_{name}.kmb"
        c.to_file(path)
        st = c.operation_statistics()
        print(f"{name:16s} BUILT Q={c.num_qubits:3d} Toff={st.num_toffoli_like:5d} zpow={st.num_z_pow():2d} cls_rat={opt['ratio']:.3f}")
        r = verify_invsqrt(path, spec, max_workers=4, exact_single_shot=True)
        print(
            f"  -> PASS  Q={int(r['num_qubits']):3d} Toff={r['toffoli_count']:6.0f} "
            f"Teq={r['toffoli_equivalent']:7.1f} Score={r['score']:10.1f} "
            f"({2076774.2/r['score']:.2f}x) w/tol={r['worst_error_over_tolerance']:.3f} ({r['seconds']:.1f}s)"
        )
        if best is None or r["score"] < best[0]:
            best = (r["score"], name, path, r)
        else:
            os.remove(path)
    if best:
        print(f"\nBEST v13: {best[1]} Score={best[0]:.1f} ({2076774.2/best[0]:.2f}x) path={best[2]}")
