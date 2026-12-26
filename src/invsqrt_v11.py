# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""invsqrt v11 compiler: merged-lookup + lifetime-extended QROM + zero-tail LSB->MSB!

Breakthrough over v10 (Q=82, Toff=3,774, Score=360,412.7):
In v10, QROM was called 5 times (init t0, init/del c1 x2, init/del c2 x2 = ~1,395T for m=7!).
Notice peak Q=82 occurs ONLY during p1 = c1 * d1:
  - During phase_overlap(t0): only x(22)+e(5)+t0(26) = 53 qubits are live (29 spare qubits!).
  - During phase_overlap(p1): only x(22)+e(5)+p1(21)+2 = 50 qubits are live (32 spare qubits!).
  - During p2 = c2 * q2:      only x(22)+e(5)+p2(14)+c2(10)+q2(12)+12 = 75 qubits are live!
Therefore, at ZERO peak-qubit cost:
  1. Merge (t0, c2) into a SINGLE init_lookup! Phase t0, del_lookup(t0), immediately run
     p2 = c2 * q2 keeping c2 AND q2 alive across phase_overlap(p2), uncompute p2 & q2,
     del_lookup(c2). (Eliminates 2 full QROM lookups = -558T!)
  2. Keep c1 alive across phase_overlap(p1) before uncomputing p1 and del_lookup(c1).
     (Eliminates 1 full QROM lookup = -279T!)
  3. Also test merging (t0, c1, c2) into ONE lookup and `t0+c1` merged + separate `c2`!
  4. Sweeps m=6, m=7, m=8 (with tightened exact bit-widths passing all 3.13M inputs!).
"""

from __future__ import annotations

import kickmix as km

from invsqrt_opt import _merge_tables, normalize_1bit
from invsqrt_v7 import _fit_factored_deg2, phase_overlap_signed
from invsqrt_v9 import _mul_into_notail, _square_notail


def _del_lookup_pad(b: km.CircuitBuilder, tab: list[int], addr: km.array, tgt: list[km.q]) -> None:
    n_pad = max(0, len(addr) - len(tgt))
    if n_pad:
        pad = list(b.alloc_qubits(n_pad))
        b.del_lookup(table=tab, address=addr, target=km.array(tgt + pad))
        b.free(km.array(pad))
    else:
        b.del_lookup(table=tab, address=addr, target=km.array(tgt))


def build_invsqrt_v11(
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
    adder1: str = "gidney_ctrl",
    adder2: str = "gidney_and",
    schedule: str = "merge_02_keep1",  # "merge_02_keep1" | "merge_01_keep2" | "merge_012"
) -> tuple[km.Circuit, dict]:
    """Build v11 zero-tail + lifetime-extended merged-QROM invsqrt circuit."""
    opt = _fit_factored_deg2(m, g0, g1, c1b, c2b, d1b, d2b, q2b, drop0=drop0, drop1=drop1, mode="separate")
    assert opt["ratio"] < 1.0, f"Classical failed: ratio={opt['ratio']:.4f} wx={opt['worst_x']}"

    k0_frac, p1_frac = opt["k0_frac"], opt["p1_frac"]
    k1_frac, k2_frac = opt["k1_frac"], opt["k2_frac"]
    d1_len, d2_len = opt["d1_len"], opt["d2_len"]
    p1_bits, p2_bits = opt["p1_bits"], opt["p2_bits"]
    t0_list = opt["t0"].tolist()
    t1_list = opt["t1"].tolist()
    t2_list = opt["t2"].tolist()
    t0_sh = [v >> drop0 for v in t0_list] if drop0 else t0_list
    c0_eff = k0_frac - drop0

    b = km.CircuitBuilder()
    x = b.create_quantum_register(22, "x")
    e = list(b.alloc_qubits(5))
    s = e[1:5]
    normalize_1bit(b, list(x), e, reverse=False)
    addr = km.array([x[21 - m + k] for k in range(m)] + [e[0]])
    full_d = 21 - m
    d1_q = list(x[full_d - d1_len:full_d])
    d2_q = list(x[full_d - d2_len:full_d])

    def _run_p1_with_c1(c1):
        p1 = list(b.alloc_qubits(p1_bits))
        _mul_into_notail(b, c1, d1_q, p1, a_frac=k1_frac, d_len=d1_len, out_frac=p1_frac,
                         subtract=False, reverse=False, adder=adder1)
        phase_overlap_signed(b, p1[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=True)
        _mul_into_notail(b, c1, d1_q, p1, a_frac=k1_frac, d_len=d1_len, out_frac=p1_frac,
                         subtract=True, reverse=True, adder=adder1)
        b.free(km.array(p1))

    def _run_p2_with_c2(c2):
        q2 = list(b.alloc_qubits(q2b))
        _square_notail(b, d2_q, q2, reverse=False, adder=adder2)
        p2 = list(b.alloc_qubits(p2_bits))
        _mul_into_notail(b, c2, q2, p2, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac,
                         subtract=False, reverse=False, adder=adder2)
        phase_overlap_signed(b, p2[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=False)
        _mul_into_notail(b, c2, q2, p2, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac,
                         subtract=True, reverse=True, adder=adder2)
        b.free(km.array(p2))
        _square_notail(b, d2_q, q2, reverse=True, adder=adder2)
        b.free(km.array(q2))

    if schedule == "merge_02_keep1":
        c0 = list(b.alloc_qubits(c0_eff))
        c2 = list(b.alloc_qubits(c2b))
        tab_02 = _merge_tables([t0_sh, t2_list], [c0_eff, c2b])
        b.init_lookup(table=tab_02, address=addr, target=km.array(c0 + c2))
        phase_overlap_signed(b, c0, list(x), s, buf_frac=c0_eff, n_p=10, negate=False)
        _del_lookup_pad(b, t0_sh, addr, c0)
        b.free(km.array(c0))
        _run_p2_with_c2(c2)
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))

        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        _run_p1_with_c1(c1)
        _del_lookup_pad(b, t1_list, addr, c1)
        b.free(km.array(c1))

    elif schedule == "merge_01_keep2":
        c0 = list(b.alloc_qubits(c0_eff))
        c1 = list(b.alloc_qubits(c1b))
        tab_01 = _merge_tables([t0_sh, t1_list], [c0_eff, c1b])
        b.init_lookup(table=tab_01, address=addr, target=km.array(c0 + c1))
        phase_overlap_signed(b, c0, list(x), s, buf_frac=c0_eff, n_p=10, negate=False)
        _del_lookup_pad(b, t0_sh, addr, c0)
        b.free(km.array(c0))
        _run_p1_with_c1(c1)
        _del_lookup_pad(b, t1_list, addr, c1)
        b.free(km.array(c1))

        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        _run_p2_with_c2(c2)
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))

    elif schedule == "merge_012":
        c0 = list(b.alloc_qubits(c0_eff))
        c1 = list(b.alloc_qubits(c1b))
        c2 = list(b.alloc_qubits(c2b))
        tab_all = _merge_tables([t0_sh, t1_list, t2_list], [c0_eff, c1b, c2b])
        b.init_lookup(table=tab_all, address=addr, target=km.array(c0 + c1 + c2))
        phase_overlap_signed(b, c0, list(x), s, buf_frac=c0_eff, n_p=10, negate=False)
        _del_lookup_pad(b, t0_sh, addr, c0)
        b.free(km.array(c0))
        _run_p2_with_c2(c2)
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))
        _run_p1_with_c1(c1)
        _del_lookup_pad(b, t1_list, addr, c1)
        b.free(km.array(c1))
    else:
        raise ValueError(schedule)

    normalize_1bit(b, list(x), e, reverse=True)
    b.free(km.array(e))
    return b.finish_circuit(), opt


if __name__ == "__main__":
    from verifiers import ProblemSpecInvSqrt, verify_invsqrt
    spec = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
    cfgs = [
        ("m7_02_gc_ga",  dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_and", schedule="merge_02_keep1")),
        ("m7_02_cu_ga",  dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, adder1="cuccaro",     adder2="gidney_and", schedule="merge_02_keep1")),
        ("m7_01_gc_ga",  dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_and", schedule="merge_01_keep2")),
        ("m7_012_gc_ga", dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_and", schedule="merge_012")),
        ("m7_012_cu_ga", dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, adder1="cuccaro",     adder2="gidney_and", schedule="merge_012")),
        ("m7_012_gc_cu", dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="cuccaro",    schedule="merge_012")),
        ("m6_02_gc_ga",  dict(m=6, g0=1, g1=4, c1b=20, c2b=14, d1b=15, d2b=15, q2b=15, drop0=0, drop1=0, adder1="gidney_ctrl", adder2="gidney_and", schedule="merge_02_keep1")),
        ("m6_012_gc_ga", dict(m=6, g0=1, g1=4, c1b=20, c2b=14, d1b=15, d2b=15, q2b=15, drop0=0, drop1=0, adder1="gidney_ctrl", adder2="gidney_and", schedule="merge_012")),
        ("m8_02_gc_ga",  dict(m=8, g0=1, g1=4, c1b=16, c2b=9,  d1b=13, d2b=11, q2b=11, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_and", schedule="merge_02_keep1")),
        ("m8_012_gc_ga", dict(m=8, g0=1, g1=4, c1b=16, c2b=9,  d1b=13, d2b=11, q2b=11, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_and", schedule="merge_012")),
        ("m8_012_d0",    dict(m=8, g0=1, g1=4, c1b=16, c2b=9,  d1b=13, d2b=10, q2b=10, drop0=0, drop1=0, adder1="gidney_ctrl", adder2="gidney_and", schedule="merge_012")),
    ]
    best = None
    for name, kw in cfgs:
        opt = _fit_factored_deg2(kw["m"], kw["g0"], kw["g1"], kw["c1b"], kw["c2b"], kw["d1b"], kw["d2b"], kw["q2b"], kw["drop0"], kw["drop1"], "separate")
        print(f"cls {name:14s}: ratio={opt['ratio']:.4f} p1={opt['p1_bits']} p2={opt['p2_bits']}")
        if opt["ratio"] < 0.99:
            c, _ = build_invsqrt_v11(**kw)
            path = f"artifacts/invsqrt_v11_{name}.kmb"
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
        print(f"\nBEST v11: {best[1]} Score={best[0]:.1f}")
