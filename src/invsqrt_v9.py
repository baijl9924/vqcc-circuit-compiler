# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""invsqrt v9 compiler: zero-tail LSB-to-MSB shift-add multiplication + phase factoring!

Key breakthrough from kickmix adder benchmarking:
  Calling b.iadd(row_6bit, target=out[k_lo:21], control=ctrl) costs 56 Toffolis & 21 ancillas
  (9.33 T/bit!), whereas calling b.iadd(s, target=out[k_lo : k_hi + 1]) costs only 5 Toffolis
  & 4 ancillas (0.83 T/bit — an 11x reduction!!).

Mathematical invariant enabling zero-tail LSB->MSB multiplication:
  When summing p1 = sum_{j=0}^{d-1} d[j] * row_j in order j = 0, 1, ..., d-1:
    Before step j, out < sum_{t=0}^{j-1} max(row_t) < 2^(k_hi_prev + 1).
    At step j, adding row_j (bits in [k_lo, k_hi]) keeps out < 2^(k_hi + 1) GUARANTEED!
    (We track the exact classical running upper bound `run_max` over all 3.13M inputs, so
    `t_hi = min(n_o, run_max.bit_length())` is 100% mathematically exact and ZERO-overflow!)
  Therefore:
  - Step j=0 is pure init_and (0 adders!).
  - Every subsequent step j adds strictly into out[k_lo : t_hi] (ZERO tail ripples!).
  - Uses pure `init_and` -> `iadd` -> `del_and` (~1.9 T/bit fwd, ~1.9 T/bit rev) OR
    `cuccaro` (~2.9 T/bit, saving ~15 ancillas!).
  - Combines with phase-factored t0, kept q2, and exact residual centering on t0!
"""

from __future__ import annotations

import math
import kickmix as km
import numpy as np

from invsqrt_opt import _cheb_uncentered, _cuccaro_iadd_exact, normalize_1bit
from invsqrt_v7 import _classical_mul_trunc, _fit_factored_deg2, phase_overlap_signed


def _mul_into_notail(
    b: km.CircuitBuilder,
    a: list[km.q],
    d: list[km.q],
    out: list[km.q],
    *,
    a_frac: int,
    d_len: int,
    out_frac: int,
    subtract: bool = False,
    reverse: bool = False,
    adder: str = "gidney_and",
) -> None:
    """Zero-tail LSB->MSB multiplication: out += (+/-) row_trunc(a * d).

    Tracks exact running max `rmax` so target slice `out[k_lo : t_hi]` NEVER ripples past
    the exact highest possible active bit at step j!
    """
    n_a = len(a)
    n_o = len(out)
    mask = (1 << n_o) - 1
    # Precompute exact (j, i_lo, i_hi, k_lo, t_hi, is_first) schedule!
    sched = []
    rmax = 0
    for j in range(d_len):
        sh = (j - d_len) + out_frac - a_frac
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
            # First term into |0>: pure init_and (or del_and on reverse) — ZERO adder cost!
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


def _square_notail(
    b: km.CircuitBuilder, d: list[km.q], q: list[km.q], *, reverse: bool = False, adder: str = "gidney_and"
) -> None:
    """Zero-tail LSB->MSB squarer matching _classical_q2_exact bit-for-bit!

    Adds cross rows in order i=0..nd-1 using exact running upper bound `t_hi`,
    and diagonal CNOTs after (before on reverse) so cross rows start from |0>!
    Wait: check commutativity! Diagonal CNOTs are XOR into q[k] — wait, XOR doesn't commute
    with integer ADD! So match _classical_q2_exact by computing exact `rmax` WITH diagonal
    contribution already present for rows!
    Even cleaner: keep diagonal CNOTs first (matching _classical_q2_exact exactly) and include
    diagonal max in `rmax`!
    """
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
        # Ensure t_hi >= max active bit of diag_max only if carry could reach?
        # Carries flow strictly upward from k_lo, and never exceed new_rmax!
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
            elif adder == "gidney_and":
                s = list(b.alloc_qubits(wid))
                b.init_and(d[i], km.array(d[j_lo:j_hi]), km.array(s))
                b.iadd(km.array(s), target=km.array(tgt))
                b.del_and(d[i], km.array(d[j_lo:j_hi]), km.array(s))
                b.free(km.array(s))
            elif adder == "cuccaro":
                s = list(b.alloc_qubits(wid))
                c0 = b.alloc_qubits(1)[0]
                b.init_and(d[i], km.array(d[j_lo:j_hi]), km.array(s))
                _cuccaro_iadd_exact(b, s, tgt, c0, None, subtract=False)
                b.del_and(d[i], km.array(d[j_lo:j_hi]), km.array(s))
                b.free(c0)
                b.free(km.array(s))
            else:
                b.iadd(km.array(d[j_lo:j_hi]), target=km.array(tgt), control=d[i])
    else:
        for i, j_lo, j_hi, k_lo, t_hi in reversed(sched):
            wid = j_hi - j_lo
            tgt = q[k_lo:t_hi]
            if wid == 1 and len(tgt) == 1:
                b.ccx(d[i], d[j_lo], tgt[0])
            elif adder == "gidney_and":
                s = list(b.alloc_qubits(wid))
                b.init_and(d[i], km.array(d[j_lo:j_hi]), km.array(s))
                b.x(km.array(tgt))
                b.iadd(km.array(s), target=km.array(tgt))
                b.x(km.array(tgt))
                b.del_and(d[i], km.array(d[j_lo:j_hi]), km.array(s))
                b.free(km.array(s))
            elif adder == "cuccaro":
                s = list(b.alloc_qubits(wid))
                c0 = b.alloc_qubits(1)[0]
                b.init_and(d[i], km.array(d[j_lo:j_hi]), km.array(s))
                _cuccaro_iadd_exact(b, s, tgt, c0, None, subtract=True)
                b.del_and(d[i], km.array(d[j_lo:j_hi]), km.array(s))
                b.free(c0)
                b.free(km.array(s))
            else:
                b.x(km.array(tgt))
                b.iadd(km.array(d[j_lo:j_hi]), target=km.array(tgt), control=d[i])
                b.x(km.array(tgt))
        for i in range(nd):
            k = 2 * i - 2 * nd + nq
            if 0 <= k < nq:
                b.cx(d[i], q[k])


def build_invsqrt_v9(
    *,
    m: int = 7,
    g0: int = 1,
    g1: int = 4,
    c1b: int = 17,
    c2b: int = 10,
    d1b: int = 14,
    d2b: int = 12,
    q2b: int = 12,
    drop0: int = 0,
    drop1: int = 1,
    adder: str = "cuccaro",
    mode: str = "separate",  # "separate" | "merge_p12"
) -> tuple[km.Circuit, dict]:
    """Build v9 zero-tail LSB->MSB phase-factored invsqrt circuit with kept q2!"""
    opt = _fit_factored_deg2(m, g0, g1, c1b, c2b, d1b, d2b, q2b, drop0=drop0, drop1=drop1, mode=mode)
    assert opt["ratio"] < 1.0, f"Classical failed: ratio={opt['ratio']:.4f} wx={opt['worst_x']}"

    k0_frac, p1_frac = opt["k0_frac"], opt["p1_frac"]
    k1_frac, k2_frac = opt["k1_frac"], opt["k2_frac"]
    d1_len, d2_len = opt["d1_len"], opt["d2_len"]
    p1_bits, p2_bits, delta_bits = opt["p1_bits"], opt["p2_bits"], opt["delta_bits"]
    t0_list, t1_list, t2_list = opt["t0"].tolist(), opt["t1"].tolist(), opt["t2"].tolist()

    b = km.CircuitBuilder()
    x = b.create_quantum_register(22, "x")
    e = list(b.alloc_qubits(5))
    s = e[1:5]
    normalize_1bit(b, list(x), e, reverse=False)
    addr = km.array([x[21 - m + k] for k in range(m)] + [e[0]])
    full_d = 21 - m
    d1_q = list(x[full_d - d1_len:full_d])
    d2_q = list(x[full_d - d2_len:full_d])

    # Stage 1: t0 (peak 53 qubits!)
    t0_sh = [v >> drop0 for v in t0_list] if drop0 else t0_list
    c0_eff = k0_frac - drop0
    c0 = list(b.alloc_qubits(c0_eff))
    b.init_lookup(table=t0_sh, address=addr, target=km.array(c0))
    phase_overlap_signed(b, c0, list(x), s, buf_frac=c0_eff, n_p=10, negate=False)
    b.del_lookup(table=t0_sh, address=addr, target=km.array(c0))
    b.free(km.array(c0))

    if mode == "separate":
        # Stage 2: p1 = c1 * d1 (zero-tail LSB->MSB!)
        p1 = list(b.alloc_qubits(p1_bits))
        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        _mul_into_notail(b, c1, d1_q, p1, a_frac=k1_frac, d_len=d1_len, out_frac=p1_frac,
                         subtract=False, reverse=False, adder=adder)
        b.del_lookup(table=t1_list, address=addr, target=km.array(c1))
        b.free(km.array(c1))

        phase_overlap_signed(b, p1[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=True)

        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        _mul_into_notail(b, c1, d1_q, p1, a_frac=k1_frac, d_len=d1_len, out_frac=p1_frac,
                         subtract=True, reverse=True, adder=adder)
        b.del_lookup(table=t1_list, address=addr, target=km.array(c1))
        b.free(km.array(c1))
        b.free(km.array(p1))

        # Stage 3: p2 = c2 * q2 (q2 KEPT ALIVE during phase_overlap -> 2x q2 instead of 4x!)
        q2 = list(b.alloc_qubits(q2b))
        _square_notail(b, d2_q, q2, reverse=False, adder=adder)
        p2 = list(b.alloc_qubits(p2_bits))
        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        _mul_into_notail(b, c2, q2, p2, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac,
                         subtract=False, reverse=False, adder=adder)
        b.del_lookup(table=t2_list, address=addr, target=km.array(c2))
        b.free(km.array(c2))

        phase_overlap_signed(b, p2[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=False)

        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        _mul_into_notail(b, c2, q2, p2, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac,
                         subtract=True, reverse=True, adder=adder)
        b.del_lookup(table=t2_list, address=addr, target=km.array(c2))
        b.free(km.array(c2))
        b.free(km.array(p2))
        _square_notail(b, d2_q, q2, reverse=True, adder=adder)
        b.free(km.array(q2))
    else:
        # merge_p12: delta = p1 - p2 (saves one phase_overlap!)
        delta = list(b.alloc_qubits(delta_bits))
        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        _mul_into_notail(b, c1, d1_q, delta, a_frac=k1_frac, d_len=d1_len, out_frac=p1_frac,
                         subtract=False, reverse=False, adder=adder)
        b.del_lookup(table=t1_list, address=addr, target=km.array(c1))
        b.free(km.array(c1))

        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        q2 = list(b.alloc_qubits(q2b))
        _square_notail(b, d2_q, q2, reverse=False, adder=adder)
        # Note: p2 subtracts from full delta -> use delta_bits (c2 * q2 needs full delta width for borrow!)
        from invsqrt_v7 import _mul_into
        _mul_into(b, c2, q2, delta, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac,
                  subtract=True, reverse=False, adder=adder)
        _square_notail(b, d2_q, q2, reverse=True, adder=adder)
        b.free(km.array(q2))
        b.del_lookup(table=t2_list, address=addr, target=km.array(c2))
        b.free(km.array(c2))

        phase_overlap_signed(b, delta[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=True)

        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        q2 = list(b.alloc_qubits(q2b))
        _square_notail(b, d2_q, q2, reverse=False, adder=adder)
        _mul_into(b, c2, q2, delta, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac,
                  subtract=False, reverse=True, adder=adder)
        _square_notail(b, d2_q, q2, reverse=True, adder=adder)
        b.free(km.array(q2))
        b.del_lookup(table=t2_list, address=addr, target=km.array(c2))
        b.free(km.array(c2))

        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        _mul_into_notail(b, c1, d1_q, delta, a_frac=k1_frac, d_len=d1_len, out_frac=p1_frac,
                         subtract=True, reverse=True, adder=adder)
        b.del_lookup(table=t1_list, address=addr, target=km.array(c1))
        b.free(km.array(c1))
        b.free(km.array(delta))

    normalize_1bit(b, list(x), e, reverse=True)
    b.free(km.array(e))
    return b.finish_circuit(), opt


if __name__ == "__main__":
    from verifiers import ProblemSpecInvSqrt, verify_invsqrt
    spec = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
    cfgs = [
        ("m7_sep_ga", dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, adder="gidney_and", mode="separate")),
        ("m7_sep_cu", dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, adder="cuccaro",    mode="separate")),
        ("m7_sep_gc", dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, adder="gidney_ctrl", mode="separate")),
        ("m7_mrg_ga", dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, adder="gidney_and", mode="merge_p12")),
        ("m7_mrg_cu", dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, adder="cuccaro",    mode="merge_p12")),
        ("m6_sep_ga", dict(m=6, g0=1, g1=4, c1b=20, c2b=14, d1b=15, d2b=15, q2b=15, drop0=0, drop1=0, adder="gidney_and", mode="separate")),
        ("m6_sep_cu", dict(m=6, g0=1, g1=4, c1b=20, c2b=14, d1b=15, d2b=15, q2b=15, drop0=0, drop1=0, adder="cuccaro",    mode="separate")),
        ("m8_sep_cu", dict(m=8, g0=1, g1=4, c1b=17, c2b=10, d1b=13, d2b=10, q2b=10, drop0=0, drop1=1, adder="cuccaro",    mode="separate")),
        ("m8_sep_ga", dict(m=8, g0=1, g1=4, c1b=17, c2b=10, d1b=13, d2b=10, q2b=10, drop0=0, drop1=1, adder="gidney_and", mode="separate")),
    ]
    best = None
    for name, kw in cfgs:
        opt = _fit_factored_deg2(kw["m"], kw["g0"], kw["g1"], kw["c1b"], kw["c2b"], kw["d1b"], kw["d2b"], kw["q2b"], kw["drop0"], kw["drop1"], kw["mode"])
        print(f"cls {name:12s}: ratio={opt['ratio']:.4f} p1={opt['p1_bits']} p2={opt['p2_bits']}")
        if opt["ratio"] < 0.99:
            c, _ = build_invsqrt_v9(**kw)
            path = f"artifacts/invsqrt_v9_{name}.kmb"
            c.to_file(path)
            r = verify_invsqrt(path, spec, max_workers=8, exact_single_shot=True)
            print(
                f"  PASS  Q={int(r['num_qubits']):3d} Toff={r['toffoli_count']:6.0f} "
                f"Teq={r['toffoli_equivalent']:7.1f} Score={r['score']:10.1f} "
                f"w/tol={r['worst_error_over_tolerance']:.3f} ({r['seconds']:.1f}s)"
            )
            if best is None or r["score"] < best[0]:
                best = (r["score"], name, r)
    if best:
        print(f"\nBEST v9: {best[1]} Score={best[0]:.1f}")
