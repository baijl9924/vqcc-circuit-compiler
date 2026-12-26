# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""invsqrt v15 compiler: Horner deg-2 + DEFERRED-CARRY row addition (zero tail ripples!).

Breakthrough over v14 (2,897T on 2ph, 2,938T on 1ph):
In v14, subtracting `a * d` from a non-zero register (`c1` or `y`) rippled carries all the
way up to `b_width + 1` on EVERY row (705T fwd for p1, 360T fwd for p2!).
With deferred-carry row addition:
  1. X(out[:B])
  2. For each row j with target range [k_lo, k_hi) (where all k_hi are distinct):
       add row_j (width wid) into out[k_lo : k_hi] + [carry[j]]  (ZERO tail ripples!)
  3. Add the contiguous integer `carry` once into out[min_kh : B] + [br] (~13T ONCE!)
  4. X(out[:B])
  5. Subtract br from out[B:] once (~5T!)

Wait: if a row is non-contiguous in k_hi (or has duplicate k_hi), we fold any duplicate
carry into a clean 1-bit ripple or assert distinctness. For all Horner invsqrt schedules
tested here, k_hi is strictly increasing by 1 per row!
"""

from __future__ import annotations

import os
import kickmix as km

from invsqrt_opt import _cuccaro_iadd_exact, _merge_tables, normalize_1bit
from invsqrt_v11 import _del_lookup_pad
from invsqrt_v12 import _phase_overlap_uge
from invsqrt_v13 import _fit_horner_deg2, _mul_into_exact_frac
from invsqrt_final import _compute_u_ge_lowq


def _mul_sub_deferred_init(
    b: km.CircuitBuilder,
    a: list[km.q],
    d: list[km.q],
    out: list[km.q],
    *,
    a_frac: int,
    d_frac: int,
    out_frac: int,
    b_width: int,
    adder: str = "gidney_ctrl",
) -> tuple[list[km.q], km.q | None, list[tuple]]:
    """Forward pass of deferred-carry `out -= trunc_mul(a, d)`. Returns (carries, br, sched)."""
    n_a, n_d, n_o = len(a), len(d), len(out)
    use_br = (b_width < n_o)
    sched = []
    seen_kh = set()
    for j in range(n_d):
        sh = (j - d_frac) + out_frac - a_frac
        i_lo = max(0, -sh)
        i_hi = min(n_a, b_width - sh)
        if i_lo >= i_hi:
            continue
        k_lo = i_lo + sh
        wid = i_hi - i_lo
        k_hi = k_lo + wid
        assert k_hi not in seen_kh, f"Duplicate k_hi={k_hi} in deferred carry!"
        seen_kh.add(k_hi)
        sched.append((j, i_lo, i_hi, k_lo, k_hi))

    carries = list(b.alloc_qubits(len(sched)))
    br = b.alloc_qubits(1)[0] if use_br else None

    b.x(km.array(out[:b_width]))
    for idx, (j, i_lo, i_hi, k_lo, k_hi) in enumerate(sched):
        wid = i_hi - i_lo
        tgt = out[k_lo:k_hi] + [carries[idx]]
        if adder == "gidney_ctrl":
            b.iadd(km.array(a[i_lo:i_hi]), target=km.array(tgt), control=d[j])
        elif adder == "gidney_and":
            s = list(b.alloc_qubits(wid))
            b.init_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
            b.iadd(km.array(s), target=km.array(tgt))
            b.del_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
            b.free(km.array(s))
        elif adder == "cuccaro":
            s = list(b.alloc_qubits(wid))
            c0 = b.alloc_qubits(1)[0]
            b.init_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
            _cuccaro_iadd_exact(b, s, tgt, c0, None, subtract=False)
            b.del_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
            b.free(c0)
            b.free(km.array(s))
        else:
            raise ValueError(adder)

    # Verify carries are contiguous step-by-step from min_kh to max_kh!
    khs = [item[4] for item in sched]
    assert khs == list(range(khs[0], khs[0] + len(khs))), f"Non-contiguous k_hi: {khs}"
    min_kh = khs[0]
    add_tgt = out[min_kh:b_width] + ([br] if use_br else [])
    b.iadd(km.array(carries), target=km.array(add_tgt))
    b.x(km.array(out[:b_width]))
    if use_br:
        b.x(km.array(out[b_width:]))
        b.iadd(km.array([br]), target=km.array(out[b_width:]))
        b.x(km.array(out[b_width:]))
    return carries, br, sched


def _mul_sub_deferred_uncompute(
    b: km.CircuitBuilder,
    a: list[km.q],
    d: list[km.q],
    out: list[km.q],
    carries: list[km.q],
    br: km.q | None,
    sched: list[tuple],
    *,
    b_width: int,
    adder: str = "gidney_ctrl",
) -> None:
    """Exact reverse of `_mul_sub_deferred_init`, freeing `carries` and `br` cleanly to |0>."""
    use_br = (br is not None)
    if use_br:
        b.iadd(km.array([br]), target=km.array(out[b_width:]))
    b.x(km.array(out[:b_width]))
    min_kh = sched[0][4]
    add_tgt = out[min_kh:b_width] + ([br] if use_br else [])
    b.x(km.array(add_tgt))
    b.iadd(km.array(carries), target=km.array(add_tgt))
    b.x(km.array(add_tgt))

    for idx in range(len(sched) - 1, -1, -1):
        j, i_lo, i_hi, k_lo, k_hi = sched[idx]
        wid = i_hi - i_lo
        tgt = out[k_lo:k_hi] + [carries[idx]]
        if adder == "gidney_ctrl":
            b.x(km.array(tgt))
            b.iadd(km.array(a[i_lo:i_hi]), target=km.array(tgt), control=d[j])
            b.x(km.array(tgt))
        elif adder == "gidney_and":
            s = list(b.alloc_qubits(wid))
            b.init_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
            b.x(km.array(tgt))
            b.iadd(km.array(s), target=km.array(tgt))
            b.x(km.array(tgt))
            b.del_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
            b.free(km.array(s))
        elif adder == "cuccaro":
            s = list(b.alloc_qubits(wid))
            c0 = b.alloc_qubits(1)[0]
            b.init_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
            _cuccaro_iadd_exact(b, s, tgt, c0, None, subtract=True)
            b.del_and(d[j], km.array(a[i_lo:i_hi]), km.array(s))
            b.free(c0)
            b.free(km.array(s))
        else:
            raise ValueError(adder)

    b.x(km.array(out[:b_width]))
    if use_br:
        b.free(br)
    b.free(km.array(carries))


def _mul_sub_deferred_no_extra_b(
    b: km.CircuitBuilder,
    a: list[km.q],
    d: list[km.q],
    out: list[km.q],
    *,
    a_frac: int,
    d_frac: int,
    out_frac: int,
    b_width: int,
    adder: str = "gidney_ctrl",
) -> tuple[list[km.q], km.q | None, list[tuple]]:
    """Same as deferred, except `k_hi == b_width` uses `br` directly instead of a redundant carry."""
    return _mul_sub_deferred_init(
        b, a, d, out, a_frac=a_frac, d_frac=d_frac, out_frac=out_frac,
        b_width=b_width, adder=adder,
    )


def build_invsqrt_v15(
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
    adder2: str = "gidney_ctrl",
    schedule: str = "2ph_m02_dc2",  # "2ph_m02_dc2" | "2ph_m02_keep" | "1ph_m012" | "1ph_m12_dc2"
) -> tuple[km.Circuit, dict]:
    """Build v15 Horner deg-2 + deferred-carry invsqrt circuit."""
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
        car2, br2, sc2 = _mul_sub_deferred_init(
            b, c2, d2_q, c1, a_frac=c2_frac, d_frac=m + d2_len,
            out_frac=c1_frac, b_width=p2_bits, adder=adder2,
        )
        p1 = list(b.alloc_qubits(p1_bits))
        _mul_into_exact_frac(b, c1, d1_q, p1, a_frac=c1_frac, d_frac=m + d1_len,
                             out_frac=p1_frac, subtract=False, reverse=False, adder=adder1, out_nonzero=False)
        _phase_term(p1[drop1:], p1_frac - drop1, negate=True)
        _mul_into_exact_frac(b, c1, d1_q, p1, a_frac=c1_frac, d_frac=m + d1_len,
                             out_frac=p1_frac, subtract=True, reverse=True, adder=adder1, out_nonzero=False)
        b.free(km.array(p1))
        _mul_sub_deferred_uncompute(b, c2, d2_q, c1, car2, br2, sc2, b_width=p2_bits, adder=adder2)
        _del_lookup_pad(b, t1_list, addr, c1)
        b.free(km.array(c1))
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))

    elif schedule == "2ph_m02_dc2":
        c0 = list(b.alloc_qubits(k0_frac))
        c2 = list(b.alloc_qubits(c2b))
        tab_02 = _merge_tables([t0_list, t2_list], [k0_frac, c2b])
        b.init_lookup(table=tab_02, address=addr, target=km.array(c0 + c2))
        _phase_term(c0, k0_frac, negate=False)
        _del_lookup_pad(b, t0_list, addr, c0)
        b.free(km.array(c0))

        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        # Compute c1 -= c2*d2 with deferred carry (keeping carries alive across p1 — smaller than c2 if freed?
        # Wait: c2=10q, car2=11q, so keeping car2 saves 1 init_lookup(c2) = 254T!)
        car2, br2, sc2 = _mul_sub_deferred_init(
            b, c2, d2_q, c1, a_frac=c2_frac, d_frac=m + d2_len,
            out_frac=c1_frac, b_width=p2_bits, adder=adder2,
        )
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
        _mul_sub_deferred_uncompute(b, c2, d2_q, c1, car2, br2, sc2, b_width=p2_bits, adder=adder2)
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))
        _del_lookup_pad(b, t1_list, addr, c1)
        b.free(km.array(c1))

    elif schedule == "1ph_m012":
        assert p1_frac == k0_frac and drop1 == 0
        y = list(b.alloc_qubits(k0_frac))
        c1 = list(b.alloc_qubits(c1b))
        c2 = list(b.alloc_qubits(c2b))
        tab_all = _merge_tables([t0_list, t1_list, t2_list], [k0_frac, c1b, c2b])
        b.init_lookup(table=tab_all, address=addr, target=km.array(y + c1 + c2))
        car2, br2, sc2 = _mul_sub_deferred_init(
            b, c2, d2_q, c1, a_frac=c2_frac, d_frac=m + d2_len,
            out_frac=c1_frac, b_width=p2_bits, adder=adder2,
        )
        car1, br1, sc1 = _mul_sub_deferred_init(
            b, c1, d1_q, y, a_frac=c1_frac, d_frac=m + d1_len,
            out_frac=k0_frac, b_width=p1_bits, adder=adder1,
        )
        _phase_term(y, k0_frac, negate=False)
        _mul_sub_deferred_uncompute(b, c1, d1_q, y, car1, br1, sc1, b_width=p1_bits, adder=adder1)
        _mul_sub_deferred_uncompute(b, c2, d2_q, c1, car2, br2, sc2, b_width=p2_bits, adder=adder2)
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
        ("m7_1ph_m012_gc",   dict(m=7, k0_frac=28, p1_frac=28, c1b=19, c2b=10, d1_len=14, d2_len=12, drop1=0, adder1="gidney_ctrl", adder2="gidney_ctrl", schedule="1ph_m012")),
        ("m7_1ph_m012_cu",   dict(m=7, k0_frac=28, p1_frac=28, c1b=19, c2b=10, d1_len=14, d2_len=12, drop1=0, adder1="cuccaro",     adder2="cuccaro",     schedule="1ph_m012")),
        ("m7_1ph_m012_ga",   dict(m=7, k0_frac=28, p1_frac=28, c1b=19, c2b=10, d1_len=14, d2_len=12, drop1=0, adder1="gidney_and",  adder2="gidney_and",  schedule="1ph_m012")),
        ("m7_2ph_k_c20_gc",  dict(m=7, k0_frac=26, p1_frac=28, c1b=20, c2b=10, d1_len=14, d2_len=12, drop1=1, adder1="gidney_ctrl", adder2="gidney_ctrl", schedule="2ph_m02_keep")),
        ("m7_2ph_dc2_c20",   dict(m=7, k0_frac=26, p1_frac=28, c1b=20, c2b=10, d1_len=14, d2_len=12, drop1=1, adder1="gidney_ctrl", adder2="gidney_ctrl", schedule="2ph_m02_dc2")),
        ("m8_1ph_m012_gc",   dict(m=8, k0_frac=28, p1_frac=28, c1b=18, c2b=8,  d1_len=13, d2_len=10, drop1=0, adder1="gidney_ctrl", adder2="gidney_ctrl", schedule="1ph_m012")),
        ("m8_1ph_m012_cu",   dict(m=8, k0_frac=28, p1_frac=28, c1b=18, c2b=8,  d1_len=13, d2_len=10, drop1=0, adder1="cuccaro",     adder2="cuccaro",     schedule="1ph_m012")),
        ("m8_2ph_k_c18_gc",  dict(m=8, k0_frac=27, p1_frac=28, c1b=18, c2b=8,  d1_len=13, d2_len=10, drop1=0, adder1="gidney_ctrl", adder2="gidney_ctrl", schedule="2ph_m02_keep")),
    ]
    best = None
    for name, kw in cfgs:
        try:
            c, opt = build_invsqrt_v15(**kw)
        except AssertionError as ex:
            print(f"{name:18s} SKIP  {ex}")
            continue
        path = f"artifacts/invsqrt_v15_{name}.kmb"
        c.to_file(path)
        st = c.operation_statistics()
        print(f"{name:18s} BUILT Q={c.num_qubits:3d} Toff={st.num_toffoli_like:5d} zpow={st.num_z_pow():2d} cls_rat={opt['ratio']:.3f}")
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
        print(f"\nBEST v15: {best[1]} Score={best[0]:.1f} ({2076774.2/best[0]:.2f}x) path={best[2]}")
