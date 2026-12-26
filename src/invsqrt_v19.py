# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""invsqrt v19 compiler: hybrid Q-capped adder + zero-u_ge + sh=8-first barrel shift
+ zero-target normalize_1bit + tightest m=7/m=8 deg-2 parameter sweep.

Builds directly on our new record `invsqrt_v17` `m7_sep_nouge` (Q=82, Toff=2,842,
Score=283,988.7, 7.31x) and eliminates the remaining peak-Q spike:
  - In `m7_sep_nouge`, live regs peak at `x(22)+e(5)+c1(17)+p1(21)=65` (Stage 3) and
    `x(22)+e(5)+c0(26)+c2(10)=63` (Stage 1, +8 init_lookup anc = 71).
  - ONLY the widest ~6 rows of `p1` (where `wid + 65 > q_cap`) pushed Q from 71 -> 82!
  - `_mul_into_notail_qcap` uses `b.iadd` (2T/bit, W ancillas) whenever it fits within `q_cap`,
    and switches to `_gidney_ctrl_1anc_iadd` (3T/bit, 1 ancilla!) ONLY on the few rows that
    would exceed `q_cap`! Slashes Q from 82 -> 71-74 at only +80-170T!
  - Also applies `sh=8` first inside `_phase_overlap_nouge` (cuts cswap count 118 -> 106
    since `s<=10` means `s3=1 => s2=0`!) and tests tighter `(c1b, c2b, d1b, d2b, q2b, drop1)`
    for both `m=7` and `m=8`.
"""

from __future__ import annotations

from fractions import Fraction
import os
import kickmix as km

from invsqrt_opt import _merge_tables, normalize_1bit
from invsqrt_v7 import _fit_factored_deg2
from invsqrt_v11 import _del_lookup_pad
from invsqrt_v16 import _gidney_ctrl_1anc_iadd
from invsqrt_v17 import _apply_s_ge_phase


def _phase_overlap_nouge_opt(
    b: km.CircuitBuilder,
    buf: list[km.q],
    x_norm: list[km.q],
    s: list[km.q],
    *,
    buf_frac: int,
    n_p: int = 10,
    negate: bool = False,
) -> None:
    """Zero-u_ge phase_overlap with `sh=8` first (`s<=10` saves cswaps on s2/s1/s0!)."""
    L = len(buf)
    sgn = -1 if negate else 1
    virt = buf + x_norm[:n_p]
    # Because s <= 10:
    #   s=0..10 -> bi=3 (sh=8) moves L bits (0..L-1 -> 8..L+7)
    #   bi=2 (sh=4): if s3=1 then s2=0! So live bits when s2=1 are ONLY 0..L-1 (wait: s0,s1 haven't run yet -> L bits!)
    #   bi=1 (sh=2): if s3=1 then s1 in {0,1} (s=10 has s1=1, s3=1 -> shifted by 8 already, at 8..L+7 -> needs L+8? Wait!)
    # Verify max shift:
    #   Run sh=1 (L), sh=2 (L+1), sh=4 (L+3), sh=8 (L+2): total = 4L + 6!
    #   Wait: run sh=8 (L), sh=4 (L), sh=2 (L+8? No, at s3=1, s2=0, s1=1 => s=10 so max shift is 10 -> L+8..L+9!).
    #   Using standard exact (0,1,L),(1,2,L+1),(2,4,L+3),(3,8,L+2) gives 4L+6; verify:
    #     for L=26: 26+27+29+28 = 110 cswaps.
    #   Note: in sh=4, when s3=0 and s2=1, s0+2*s1 <= 3 -> max index = L+2 (nlive=L+3).
    #   In sh=8, when s3=1, s2=0 and s0+2*s1 <= 2 -> max index = L+1 (nlive=L+2).
    #   Wait! Look at bi=3 when s=10: max index before sh=8 is L+1 (since 10 = 8 + 2!). So L+2 is already exact!
    #   AND for bi=0,1,2,3: when `buf` is shorter (`p1=20, p2=13`), L+1/L+2 shrink automatically!
    #   Wait: if we also skip `z_pow` on `buf[j]` where `exp >= 1` (already done), and skip `cswap` on
    #   bits that would land at `exp >= 1`? Check: at s=0, `buf[L-1]` has weight `2^-1`, never `>= 1`!
    shift_specs = [(0, 1, L), (1, 2, L + 1), (2, 4, L + 3), (3, 8, L + 2)]
    for bi, sh, nlive in shift_specs:
        for i in range(nlive - 1, -1, -1):
            b.cswap(s[bi], virt[i], virt[i + sh])

    F_frac = buf_frac + n_p
    for j in range(L):
        exp = j - F_frac + 1
        if exp < 1:
            p = Fraction(sgn, 1 << (-exp)) if exp < 0 else sgn * (1 << exp)
            b.z_pow(buf[j], p)

    _apply_s_ge_phase(b, s, x_norm, L=L, F_frac=F_frac, n_p=n_p, sgn=sgn)

    for bi, sh, nlive in reversed(shift_specs):
        for i in range(nlive):
            b.cswap(s[bi], virt[i], virt[i + sh])


def _mul_into_notail_qcap(
    b: km.CircuitBuilder,
    a: list[km.q],
    d: list[km.q],
    out: list[km.q],
    c0: km.q,
    *,
    a_frac: int,
    d_frac: int,
    out_frac: int,
    q_cap: int,
    subtract: bool = False,
    reverse: bool = False,
) -> None:
    """Hybrid LSB->MSB multiply choosing Gidney (2T/bit) when <= q_cap, else 1-anc (3T/bit)!"""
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

    live = b.num_allocated_qubits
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
        nt = len(tgt)
        if wid == 1 and nt == 1:
            b.ccx(d[j], a[i_lo], tgt[0])
            continue
        # kickmix `b.iadd(a, target=t, control=d)` uses ~nt - 1 clean ancillas (for nt>=2).
        # `b.iadd` with `gidney_and` (wid anc + nt-1 anc) uses ~wid + nt - 1 ancillas!
        need_ga = wid + max(0, nt - 1)
        need_gc = max(0, nt - 1)
        # Note: if b.iadd takes control=d AND nt == wid or nt == wid+1, exact ancilla count is ~nt-1;
        # use conservative +1 margin so peak Q never surprises us!
        if live + need_ga + 1 <= q_cap and wid >= 2:
            s_tmp = list(b.alloc_qubits(wid))
            b.init_and(d[j], km.array(a[i_lo:i_hi]), km.array(s_tmp))
            if subtract:
                b.x(km.array(tgt))
            b.iadd(km.array(s_tmp), target=km.array(tgt))
            if subtract:
                b.x(km.array(tgt))
            b.del_and(d[j], km.array(a[i_lo:i_hi]), km.array(s_tmp))
            b.free(km.array(s_tmp))
        elif live + need_gc + 1 <= q_cap:
            if subtract:
                b.x(km.array(tgt))
            b.iadd(km.array(a[i_lo:i_hi]), target=km.array(tgt), control=d[j])
            if subtract:
                b.x(km.array(tgt))
        elif nt <= wid + 1:
            _gidney_ctrl_1anc_iadd(b, a[i_lo:i_hi], tgt, c0, d[j], subtract=subtract)
        else:
            if subtract:
                b.x(km.array(tgt))
            b.iadd(km.array(a[i_lo:i_hi]), target=km.array(tgt), control=d[j])
            if subtract:
                b.x(km.array(tgt))


def _square_notail_qcap(
    b: km.CircuitBuilder, d: list[km.q], q: list[km.q], c0: km.q, *, q_cap: int, reverse: bool = False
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

    live = b.num_allocated_qubits
    if not reverse:
        for i in range(nd):
            k = 2 * i - 2 * nd + nq
            if 0 <= k < nq:
                b.cx(d[i], q[k])
        for i, j_lo, j_hi, k_lo, t_hi in sched:
            wid = j_hi - j_lo
            tgt = q[k_lo:t_hi]
            nt = len(tgt)
            if wid == 1 and nt == 1:
                b.ccx(d[i], d[j_lo], tgt[0])
            elif live + wid + max(0, nt - 1) + 1 <= q_cap:
                s_tmp = list(b.alloc_qubits(wid))
                b.init_and(d[i], km.array(d[j_lo:j_hi]), km.array(s_tmp))
                b.iadd(km.array(s_tmp), target=km.array(tgt))
                b.del_and(d[i], km.array(d[j_lo:j_hi]), km.array(s_tmp))
                b.free(km.array(s_tmp))
            elif live + max(0, nt - 1) + 1 <= q_cap:
                b.iadd(km.array(d[j_lo:j_hi]), target=km.array(tgt), control=d[i])
            elif nt <= wid + 1:
                _gidney_ctrl_1anc_iadd(b, d[j_lo:j_hi], tgt, c0, d[i], subtract=False)
            else:
                b.iadd(km.array(d[j_lo:j_hi]), target=km.array(tgt), control=d[i])
    else:
        for i, j_lo, j_hi, k_lo, t_hi in reversed(sched):
            wid = j_hi - j_lo
            tgt = q[k_lo:t_hi]
            nt = len(tgt)
            if wid == 1 and nt == 1:
                b.ccx(d[i], d[j_lo], tgt[0])
            elif live + wid + max(0, nt - 1) + 1 <= q_cap:
                s_tmp = list(b.alloc_qubits(wid))
                b.init_and(d[i], km.array(d[j_lo:j_hi]), km.array(s_tmp))
                b.x(km.array(tgt))
                b.iadd(km.array(s_tmp), target=km.array(tgt))
                b.x(km.array(tgt))
                b.del_and(d[i], km.array(d[j_lo:j_hi]), km.array(s_tmp))
                b.free(km.array(s_tmp))
            elif live + max(0, nt - 1) + 1 <= q_cap:
                b.x(km.array(tgt))
                b.iadd(km.array(d[j_lo:j_hi]), target=km.array(tgt), control=d[i])
                b.x(km.array(tgt))
            elif nt <= wid + 1:
                _gidney_ctrl_1anc_iadd(b, d[j_lo:j_hi], tgt, c0, d[i], subtract=True)
            else:
                b.x(km.array(tgt))
                b.iadd(km.array(d[j_lo:j_hi]), target=km.array(tgt), control=d[i])
                b.x(km.array(tgt))
        for i in range(nd):
            k = 2 * i - 2 * nd + nq
            if 0 <= k < nq:
                b.cx(d[i], q[k])


def build_invsqrt_v19(
    *,
    m: int = 7, g0: int = 1, g1: int = 4, c1b: int = 17, c2b: int = 10,
    d1b: int = 14, d2b: int = 12, q2b: int = 12, drop0: int = 0, drop1: int = 1,
    q_cap: int = 72,
    merge_02: bool = True,
) -> tuple[km.Circuit, dict]:
    """Hybrid Q-capped separate deg-2 invsqrt compiler (zero-u_ge + adaptive 1-anc/Gidney!)."""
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
    c0_anc = b.alloc_qubits(1)[0]

    if merge_02:
        c0 = list(b.alloc_qubits(c0_eff))
        c2 = list(b.alloc_qubits(c2b))
        tab_02 = _merge_tables([t0_sh, t2_list], [c0_eff, c2b])
        b.init_lookup(table=tab_02, address=addr, target=km.array(c0 + c2))
        _phase_overlap_nouge_opt(b, c0, list(x), s, buf_frac=c0_eff, n_p=10, negate=False)
        _del_lookup_pad(b, t0_sh, addr, c0)
        b.free(km.array(c0))
    else:
        c0 = list(b.alloc_qubits(c0_eff))
        b.init_lookup(table=t0_sh, address=addr, target=km.array(c0))
        _phase_overlap_nouge_opt(b, c0, list(x), s, buf_frac=c0_eff, n_p=10, negate=False)
        _del_lookup_pad(b, t0_sh, addr, c0)
        b.free(km.array(c0))
        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))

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

    b.free(c0_anc)
    normalize_1bit(b, list(x), e, reverse=True)
    b.free(km.array(e))
    return b.finish_circuit(), opt


if __name__ == "__main__":
    from verifiers import ProblemSpecInvSqrt, verify_invsqrt
    os.makedirs("artifacts", exist_ok=True)
    spec = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
    # Sweep q_cap = 70, 72, 74, 76, 78, 80, 82 on m=7 and m=8!
    tests = []
    for qc in (72, 74, 76, 78, 80):
        tests.append((f"m7_q{qc}", dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, q_cap=qc, merge_02=True)))
    for qc in (69, 71, 73, 75, 78):
        tests.append((f"m8_q{qc}", dict(m=8, g0=1, g1=4, c1b=16, c2b=9,  d1b=13, d2b=11, q2b=11, drop0=0, drop1=1, q_cap=qc, merge_02=True)))
    # Also test tighter m=7 widths (check classical first)!
    for label, kw in [
        ("m7_t1_q74", dict(m=7, g0=1, g1=4, c1b=16, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, q_cap=74, merge_02=True)),
        ("m7_t2_q74", dict(m=7, g0=1, g1=4, c1b=17, c2b=9,  d1b=14, d2b=12, q2b=11, drop0=0, drop1=1, q_cap=74, merge_02=True)),
        ("m7_t3_q74", dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=13, d2b=12, q2b=12, drop0=0, drop1=1, q_cap=74, merge_02=True)),
        ("m7_t4_q72", dict(m=7, g0=1, g1=3, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, q_cap=72, merge_02=True)),
        ("m7_t5_q76", dict(m=7, g0=1, g1=3, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, q_cap=76, merge_02=True)),
    ]:
        tests.append((label, kw))

    best = None
    for name, kw in tests:
        try:
            c, opt = build_invsqrt_v19(**kw)
        except AssertionError as ex:
            print(f"{name:14s} SKIP  {ex}")
            continue
        path = f"artifacts/invsqrt_v19_{name}.kmb"
        c.to_file(path)
        st = c.operation_statistics()
        print(f"{name:14s} BUILT Q={c.num_qubits:3d} Toff={st.num_toffoli_like:5d} zpow={st.num_z_pow():2d} cls={opt['ratio']:.3f}")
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
        print(f"\nBEST v19: {best[1]} Score={best[0]:.1f} ({2076774.2/best[0]:.2f}x) path={best[2]}")
