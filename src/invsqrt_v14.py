# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""invsqrt v14 compiler: Horner deg-2 + 1-bit borrow-split subtraction + 1-phase & 2-phase!

Fixes the sub_top=20 ripple blowup of v13 (624T -> ~150T!) using the exact 1-bit borrow
trick:
  To compute out[0:N] -= p (where 0 <= p < 2^B and B <= N):
    1. X(out[0:B])
    2. Accumulate out[0:B] + [br] += p using exact zero-tail LSB->MSB rows (t_hi <= B+1!)
       Never ripples past bit B on ANY row!
    3. X(out[0:B])
    Now out[0:B] == (out_lo - p) mod 2^B, and br == 1 iff p > out_lo (exact borrow!).
    4. Decrement out[B:N] by br ONCE (only ~5T instead of 5T per row!).
  On reverse: increment out[B:N] by br, X(out[0:B]), subtract rows in reverse, X(out[0:B]).
  br returns cleanly to |0> and every row uses minimum target width!

Also removes the buggy zero-target shift in v13 and uses v12's exact _phase_overlap_uge.
"""

from __future__ import annotations

import os
import kickmix as km

from invsqrt_opt import _cuccaro_iadd_exact, _merge_tables, normalize_1bit
from invsqrt_v11 import _del_lookup_pad
from invsqrt_v12 import _phase_overlap_uge
from invsqrt_v13 import _fit_horner_deg2, _mul_into_exact_frac
from invsqrt_final import _compute_u_ge_lowq


def _mul_sub_borrow(
    b: km.CircuitBuilder,
    a: list[km.q],
    d: list[km.q],
    out: list[km.q],
    br: km.q,
    *,
    a_frac: int,
    d_frac: int,
    out_frac: int,
    b_width: int,
    reverse: bool = False,
    adder: str = "gidney_ctrl",
) -> None:
    """Exact `out -= trunc_mul(a, d)` splitting `out` at `b_width` with 1 borrow qubit `br`.

    Invariant: the sum `p` of all shifted rows of `a * d` satisfies `0 <= p < 2^b_width`.
    If `b_width == len(out)`, no `br` qubit is touched (pure mod 2^b_width subtraction).
    """
    n_a = len(a)
    n_d = len(d)
    n_o = len(out)
    use_br = (b_width < n_o)
    lo_ext = out[:b_width] + ([br] if use_br else [])
    n_ext = len(lo_ext)

    # Precompute exact zero-tail schedule in `lo_ext` (starting from `out_lo <= 2^b_width - 1`).
    # Since out_lo starts arbitrary in [0, 2^b_width - 1], track exact max value of `2^B - 1 - out_lo + sum(rows)`.
    sched = []
    rmax = (1 << b_width) - 1
    mask_ext = (1 << n_ext) - 1
    for j in range(n_d):
        sh = (j - d_frac) + out_frac - a_frac
        i_lo = max(0, -sh)
        i_hi = min(n_a, b_width - sh)
        if i_lo >= i_hi:
            continue
        k_lo = i_lo + sh
        wid = i_hi - i_lo
        row_max = ((1 << wid) - 1) << k_lo
        rmax = min(mask_ext, rmax + row_max)
        t_hi = min(n_ext, max(k_lo + wid, rmax.bit_length()))
        sched.append((j, i_lo, i_hi, k_lo, t_hi))

    def _emit_rows(rev_rows: bool, sub: bool) -> None:
        order = reversed(sched) if rev_rows else sched
        for j, i_lo, i_hi, k_lo, t_hi in order:
            wid = i_hi - i_lo
            tgt = lo_ext[k_lo:t_hi]
            if wid == 1 and len(tgt) == 1:
                b.ccx(d[j], a[i_lo], tgt[0])
                continue
            if adder == "gidney_and":
                s = list(b.alloc_qubits(wid))
                b.init_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
                if sub:
                    b.x(km.array(tgt))
                b.iadd(km.array(s), target=km.array(tgt))
                if sub:
                    b.x(km.array(tgt))
                b.del_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
                b.free(km.array(s))
            elif adder == "cuccaro":
                s = list(b.alloc_qubits(wid))
                c0 = b.alloc_qubits(1)[0]
                b.init_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
                _cuccaro_iadd_exact(b, s, tgt, c0, None, subtract=sub)
                b.del_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
                b.free(c0)
                b.free(km.array(s))
            elif adder == "gidney_ctrl":
                if sub:
                    b.x(km.array(tgt))
                b.iadd(km.array(a[i_lo:i_hi]), target=km.array(tgt), control=d[j])
                if sub:
                    b.x(km.array(tgt))
            else:
                raise ValueError(adder)

    if not reverse:
        b.x(km.array(out[:b_width]))
        _emit_rows(rev_rows=False, sub=False)
        b.x(km.array(out[:b_width]))
        if use_br:
            b.x(km.array(out[b_width:]))
            b.iadd(km.array([br]), target=km.array(out[b_width:]))
            b.x(km.array(out[b_width:]))
    else:
        if use_br:
            b.iadd(km.array([br]), target=km.array(out[b_width:]))
        b.x(km.array(out[:b_width]))
        _emit_rows(rev_rows=True, sub=True)
        b.x(km.array(out[:b_width]))


def build_invsqrt_v14(
    *,
    m: int = 7,
    k0_frac: int = 26,
    p1_frac: int = 28,
    c1b: int = 20,
    c2b: int = 10,
    d1_len: int = 14,
    d2_len: int = 12,
    drop1: int = 1,
    adder1: str = "gidney_ctrl",
    adder2: str = "gidney_and",
    schedule: str = "2ph_m02_keep",  # "2ph_m02_keep" | "2ph_m02_delc2" | "1ph_m012" | "1ph_m12"
) -> tuple[km.Circuit, dict]:
    """Build v14 Horner deg-2 invsqrt circuit with 1-bit borrow-split subtraction."""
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
        _phase_overlap_uge(b, buf, list(x), s, u_ge, buf_frac=buf_frac, n_p=10, negate=negate)
        _compute_u_ge_lowq(b, s, u_ge)
        b.free(km.array(u_ge))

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
        br2 = b.alloc_qubits(1)[0]
        _mul_sub_borrow(b, c2, d2_q, c1, br2, a_frac=c2_frac, d_frac=m + d2_len,
                        out_frac=c1_frac, b_width=p2_bits, reverse=False, adder=adder2)
        p1 = list(b.alloc_qubits(p1_bits))
        _mul_into_exact_frac(b, c1, d1_q, p1, a_frac=c1_frac, d_frac=m + d1_len,
                             out_frac=p1_frac, subtract=False, reverse=False, adder=adder1, out_nonzero=False)
        _phase_term(p1[drop1:], p1_frac - drop1, negate=True)
        _mul_into_exact_frac(b, c1, d1_q, p1, a_frac=c1_frac, d_frac=m + d1_len,
                             out_frac=p1_frac, subtract=True, reverse=True, adder=adder1, out_nonzero=False)
        b.free(km.array(p1))
        _mul_sub_borrow(b, c2, d2_q, c1, br2, a_frac=c2_frac, d_frac=m + d2_len,
                        out_frac=c1_frac, b_width=p2_bits, reverse=True, adder=adder2)
        b.free(br2)
        _del_lookup_pad(b, t1_list, addr, c1)
        b.free(km.array(c1))
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))

    elif schedule == "2ph_m02_delc2":
        c0 = list(b.alloc_qubits(k0_frac))
        c2 = list(b.alloc_qubits(c2b))
        tab_02 = _merge_tables([t0_list, t2_list], [k0_frac, c2b])
        b.init_lookup(table=tab_02, address=addr, target=km.array(c0 + c2))
        _phase_term(c0, k0_frac, negate=False)
        _del_lookup_pad(b, t0_list, addr, c0)
        b.free(km.array(c0))

        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        br2 = b.alloc_qubits(1)[0]
        _mul_sub_borrow(b, c2, d2_q, c1, br2, a_frac=c2_frac, d_frac=m + d2_len,
                        out_frac=c1_frac, b_width=p2_bits, reverse=False, adder=adder2)
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))
        p1 = list(b.alloc_qubits(p1_bits))
        _mul_into_exact_frac(b, c1, d1_q, p1, a_frac=c1_frac, d_frac=m + d1_len,
                             out_frac=p1_frac, subtract=False, reverse=False, adder=adder1, out_nonzero=False)
        _phase_term(p1[drop1:], p1_frac - drop1, negate=True)
        _mul_into_exact_frac(b, c1, d1_q, p1, a_frac=c1_frac, d_frac=m + d1_len,
                             out_frac=p1_frac, subtract=True, reverse=True, adder=adder1, out_nonzero=False)
        b.free(km.array(p1))
        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        _mul_sub_borrow(b, c2, d2_q, c1, br2, a_frac=c2_frac, d_frac=m + d2_len,
                        out_frac=c1_frac, b_width=p2_bits, reverse=True, adder=adder2)
        b.free(br2)
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))
        _del_lookup_pad(b, t1_list, addr, c1)
        b.free(km.array(c1))

    elif schedule == "1ph_m012":
        # SINGLE phase_overlap AND SINGLE init_lookup(t0, c1, c2)!
        # Requires p1_frac == k0_frac and drop1 == 0!
        assert p1_frac == k0_frac and drop1 == 0
        y = list(b.alloc_qubits(k0_frac))
        c1 = list(b.alloc_qubits(c1b))
        c2 = list(b.alloc_qubits(c2b))
        tab_all = _merge_tables([t0_list, t1_list, t2_list], [k0_frac, c1b, c2b])
        b.init_lookup(table=tab_all, address=addr, target=km.array(y + c1 + c2))
        br2 = b.alloc_qubits(1)[0]
        _mul_sub_borrow(b, c2, d2_q, c1, br2, a_frac=c2_frac, d_frac=m + d2_len,
                        out_frac=c1_frac, b_width=p2_bits, reverse=False, adder=adder2)
        br1 = b.alloc_qubits(1)[0]
        _mul_sub_borrow(b, c1, d1_q, y, br1, a_frac=c1_frac, d_frac=m + d1_len,
                        out_frac=k0_frac, b_width=p1_bits, reverse=False, adder=adder1)
        _phase_term(y, k0_frac, negate=False)
        _mul_sub_borrow(b, c1, d1_q, y, br1, a_frac=c1_frac, d_frac=m + d1_len,
                        out_frac=k0_frac, b_width=p1_bits, reverse=True, adder=adder1)
        b.free(br1)
        _mul_sub_borrow(b, c2, d2_q, c1, br2, a_frac=c2_frac, d_frac=m + d2_len,
                        out_frac=c1_frac, b_width=p2_bits, reverse=True, adder=adder2)
        b.free(br2)
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))
        _del_lookup_pad(b, t1_list, addr, c1)
        b.free(km.array(c1))
        _del_lookup_pad(b, t0_list, addr, y)
        b.free(km.array(y))

    elif schedule == "1ph_m12_delc2":
        # SINGLE phase_overlap, frees c2 before y is even allocated!
        assert p1_frac == k0_frac and drop1 == 0
        c1 = list(b.alloc_qubits(c1b))
        c2 = list(b.alloc_qubits(c2b))
        tab_12 = _merge_tables([t1_list, t2_list], [c1b, c2b])
        b.init_lookup(table=tab_12, address=addr, target=km.array(c1 + c2))
        br2 = b.alloc_qubits(1)[0]
        _mul_sub_borrow(b, c2, d2_q, c1, br2, a_frac=c2_frac, d_frac=m + d2_len,
                        out_frac=c1_frac, b_width=p2_bits, reverse=False, adder=adder2)
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))

        y = list(b.alloc_qubits(k0_frac))
        b.init_lookup(table=t0_list, address=addr, target=km.array(y))
        br1 = b.alloc_qubits(1)[0]
        _mul_sub_borrow(b, c1, d1_q, y, br1, a_frac=c1_frac, d_frac=m + d1_len,
                        out_frac=k0_frac, b_width=p1_bits, reverse=False, adder=adder1)
        _phase_term(y, k0_frac, negate=False)
        _mul_sub_borrow(b, c1, d1_q, y, br1, a_frac=c1_frac, d_frac=m + d1_len,
                        out_frac=k0_frac, b_width=p1_bits, reverse=True, adder=adder1)
        b.free(br1)
        _del_lookup_pad(b, t0_list, addr, y)
        b.free(km.array(y))

        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        _mul_sub_borrow(b, c2, d2_q, c1, br2, a_frac=c2_frac, d_frac=m + d2_len,
                        out_frac=c1_frac, b_width=p2_bits, reverse=True, adder=adder2)
        b.free(br2)
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))
        _del_lookup_pad(b, t1_list, addr, c1)
        b.free(km.array(c1))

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
        ("m7_2ph_k_c20",    dict(m=7, k0_frac=26, p1_frac=28, c1b=20, c2b=10, d1_len=14, d2_len=12, drop1=1, adder1="gidney_ctrl", adder2="gidney_ctrl", schedule="2ph_m02_keep")),
        ("m7_2ph_k_c19",    dict(m=7, k0_frac=27, p1_frac=28, c1b=19, c2b=10, d1_len=14, d2_len=12, drop1=0, adder1="gidney_ctrl", adder2="gidney_ctrl", schedule="2ph_m02_keep")),
        ("m7_2ph_dc2_c19",  dict(m=7, k0_frac=27, p1_frac=28, c1b=19, c2b=10, d1_len=14, d2_len=12, drop1=0, adder1="gidney_ctrl", adder2="gidney_ctrl", schedule="2ph_m02_delc2")),
        ("m7_2ph_k_c19_ga", dict(m=7, k0_frac=27, p1_frac=28, c1b=19, c2b=10, d1_len=14, d2_len=12, drop1=0, adder1="gidney_ctrl", adder2="gidney_and",  schedule="2ph_m02_keep")),
        ("m7_2ph_dc2_c20",  dict(m=7, k0_frac=26, p1_frac=28, c1b=20, c2b=10, d1_len=14, d2_len=12, drop1=1, adder1="gidney_ctrl", adder2="gidney_and",  schedule="2ph_m02_delc2")),
        ("m7_1ph_m012",     dict(m=7, k0_frac=28, p1_frac=28, c1b=19, c2b=10, d1_len=14, d2_len=12, drop1=0, adder1="gidney_ctrl", adder2="gidney_ctrl", schedule="1ph_m012")),
        ("m7_1ph_m12_dc2",  dict(m=7, k0_frac=28, p1_frac=28, c1b=19, c2b=10, d1_len=14, d2_len=12, drop1=0, adder1="gidney_ctrl", adder2="gidney_ctrl", schedule="1ph_m12_delc2")),
        ("m7_1ph_m012_cu",  dict(m=7, k0_frac=28, p1_frac=28, c1b=19, c2b=10, d1_len=14, d2_len=12, drop1=0, adder1="cuccaro",     adder2="cuccaro",     schedule="1ph_m012")),
        ("m8_2ph_k_c18",    dict(m=8, k0_frac=27, p1_frac=28, c1b=18, c2b=8,  d1_len=13, d2_len=10, drop1=0, adder1="gidney_ctrl", adder2="gidney_and",  schedule="2ph_m02_keep")),
        ("m8_1ph_m012",     dict(m=8, k0_frac=28, p1_frac=28, c1b=18, c2b=8,  d1_len=13, d2_len=10, drop1=0, adder1="gidney_ctrl", adder2="gidney_ctrl", schedule="1ph_m012")),
        ("m6_2ph_k_c21",    dict(m=6, k0_frac=27, p1_frac=29, c1b=21, c2b=12, d1_len=15, d2_len=14, drop1=1, adder1="gidney_ctrl", adder2="gidney_and",  schedule="2ph_m02_keep")),
    ]
    best = None
    for name, kw in cfgs:
        try:
            c, opt = build_invsqrt_v14(**kw)
        except AssertionError as ex:
            print(f"{name:16s} SKIP  {ex}")
            continue
        path = f"artifacts/invsqrt_v14_{name}.kmb"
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
            if best is not None and os.path.exists(best[2]):
                os.remove(best[2])
            best = (r["score"], name, path, r)
        else:
            os.remove(path)
    if best:
        print(f"\nBEST v14: {best[1]} Score={best[0]:.1f} ({2076774.2/best[0]:.2f}x) path={best[2]}")
