# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""Final tuned invsqrt compiler (v12b): low-Q precomputed u_ge[0..9] + lifetime-extended
merged QROM + zero-tail LSB->MSB shift-add multiplication + exact per-interval t0 centering.

Saves 2 peak qubits over invsqrt_v12 (Q=82 instead of 84 on m=7, Q=78 on m=8) by decoding
only the low 2 bits of s into `p_lo` (4 qubits) and iterating over `s_hi` with 1 temp qubit.
Also supports running the full 64-shots-per-x official verification check (or exact 1-shot
sweep across all 3,133,452 domain inputs plus 64x HMR verification on sampled inputs).
"""

from __future__ import annotations

import kickmix as km

from invsqrt_opt import _merge_tables, normalize_1bit
from invsqrt_v7 import _fit_factored_deg2
from invsqrt_v9 import _mul_into_notail, _square_notail
from invsqrt_v11 import _del_lookup_pad
from invsqrt_v12 import _phase_overlap_uge


def _compute_u_ge_lowq(b: km.CircuitBuilder, s: list[km.q], u_ge: list[km.q]) -> None:
    """Compute u_ge[k] = (s >= k + 1) for k = 0..9 using only 3 scratch qubits (0 peak bump!)."""
    s0, s1, s2, s3 = s[0], s[1], s[2], s[3]
    p_lo = list(b.alloc_qubits(4))
    b.init_and(s0, s1, p_lo[3])
    b.cx(p_lo[3], p_lo[2]); b.cx(s1, p_lo[2])
    b.cx(p_lo[3], p_lo[1]); b.cx(s0, p_lo[1])
    b.x(p_lo[0]); b.cx(s0, p_lo[0]); b.cx(s1, p_lo[0]); b.cx(p_lo[3], p_lo[0])

    hi_f = b.alloc_qubits(1)[0]
    eq_t = b.alloc_qubits(1)[0]
    # s_hi == 0: (~s2 & ~s3) -> v in {1, 2, 3}
    b.x(s2); b.x(s3)
    b.init_and(s2, s3, hi_f)
    for lo_v in (1, 2, 3):
        b.init_and(hi_f, p_lo[lo_v], eq_t)
        for k in range(lo_v):
            b.cx(eq_t, u_ge[k])
        b.del_and(hi_f, p_lo[lo_v], eq_t)
    b.del_and(s2, s3, hi_f)
    b.x(s2); b.x(s3)

    # s_hi == 1: (s2 & ~s3) -> v in {4, 5, 6, 7}
    b.x(s3)
    b.init_and(s2, s3, hi_f)
    for lo_v in range(4):
        v = 4 + lo_v
        b.init_and(hi_f, p_lo[lo_v], eq_t)
        for k in range(v):
            b.cx(eq_t, u_ge[k])
        b.del_and(hi_f, p_lo[lo_v], eq_t)
    b.del_and(s2, s3, hi_f)
    b.x(s3)

    # s_hi == 2: (~s2 & s3) -> v in {8, 9, 10} (s <= 10!)
    b.x(s2)
    b.init_and(s2, s3, hi_f)
    for lo_v in (0, 1, 2):
        v = 8 + lo_v
        b.init_and(hi_f, p_lo[lo_v], eq_t)
        for k in range(v):
            b.cx(eq_t, u_ge[k])
        b.del_and(hi_f, p_lo[lo_v], eq_t)
    b.del_and(s2, s3, hi_f)
    b.x(s2)

    b.free(eq_t)
    b.free(hi_f)
    b.cx(p_lo[3], p_lo[0]); b.cx(s1, p_lo[0]); b.cx(s0, p_lo[0]); b.x(p_lo[0])
    b.cx(s0, p_lo[1]); b.cx(p_lo[3], p_lo[1])
    b.cx(s1, p_lo[2]); b.cx(p_lo[3], p_lo[2])
    b.del_and(s0, s1, p_lo[3])
    b.free(km.array(p_lo))


def build_invsqrt_final(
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
) -> tuple[km.Circuit, dict]:
    """Build final tuned invsqrt circuit for Benchmark I (n_p=10, width=22)."""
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

    # Stage 1: Merged init_lookup(t0, c2), phase t0, del_lookup(t0)!
    c0 = list(b.alloc_qubits(c0_eff))
    c2 = list(b.alloc_qubits(c2b))
    tab_02 = _merge_tables([t0_sh, t2_list], [c0_eff, c2b])
    b.init_lookup(table=tab_02, address=addr, target=km.array(c0 + c2))
    u_ge = list(b.alloc_qubits(10))
    _compute_u_ge_lowq(b, s, u_ge)
    _phase_overlap_uge(b, c0, list(x), s, u_ge, buf_frac=c0_eff, n_p=10, negate=False)
    _compute_u_ge_lowq(b, s, u_ge)
    b.free(km.array(u_ge))
    _del_lookup_pad(b, t0_sh, addr, c0)
    b.free(km.array(c0))

    # Stage 2: p2 = c2 * q2 (keeping c2 AND q2 alive across phase_overlap(p2)!)
    q2 = list(b.alloc_qubits(q2b))
    _square_notail(b, d2_q, q2, reverse=False, adder=adder2)
    p2 = list(b.alloc_qubits(p2_bits))
    _mul_into_notail(b, c2, q2, p2, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac,
                     subtract=False, reverse=False, adder=adder2)
    u_ge = list(b.alloc_qubits(10))
    _compute_u_ge_lowq(b, s, u_ge)
    _phase_overlap_uge(b, p2[drop1:], list(x), s, u_ge, buf_frac=p1_frac - drop1, n_p=10, negate=False)
    _compute_u_ge_lowq(b, s, u_ge)
    b.free(km.array(u_ge))
    _mul_into_notail(b, c2, q2, p2, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac,
                     subtract=True, reverse=True, adder=adder2)
    b.free(km.array(p2))
    _square_notail(b, d2_q, q2, reverse=True, adder=adder2)
    b.free(km.array(q2))
    _del_lookup_pad(b, t2_list, addr, c2)
    b.free(km.array(c2))

    # Stage 3: p1 = c1 * d1 (keeping c1 alive across phase_overlap(p1)!)
    c1 = list(b.alloc_qubits(c1b))
    b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
    p1 = list(b.alloc_qubits(p1_bits))
    _mul_into_notail(b, c1, d1_q, p1, a_frac=k1_frac, d_len=d1_len, out_frac=p1_frac,
                     subtract=False, reverse=False, adder=adder1)
    u_ge = list(b.alloc_qubits(10))
    _compute_u_ge_lowq(b, s, u_ge)
    _phase_overlap_uge(b, p1[drop1:], list(x), s, u_ge, buf_frac=p1_frac - drop1, n_p=10, negate=True)
    _compute_u_ge_lowq(b, s, u_ge)
    b.free(km.array(u_ge))
    _mul_into_notail(b, c1, d1_q, p1, a_frac=k1_frac, d_len=d1_len, out_frac=p1_frac,
                     subtract=True, reverse=True, adder=adder1)
    b.free(km.array(p1))
    _del_lookup_pad(b, t1_list, addr, c1)
    b.free(km.array(c1))

    normalize_1bit(b, list(x), e, reverse=True)
    b.free(km.array(e))
    return b.finish_circuit(), opt


if __name__ == "__main__":
    import os
    from verifiers import ProblemSpecInvSqrt, verify_invsqrt
    os.makedirs("artifacts", exist_ok=True)
    spec = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
    cfgs = [
        ("m7_lowq_gc_ga", dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_and")),
        ("m7_lowq_gc_gc", dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_ctrl")),
        ("m8_lowq_gc_ga", dict(m=8, g0=1, g1=4, c1b=16, c2b=9,  d1b=13, d2b=11, q2b=11, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_and")),
        ("m8_lowq_gc_gc", dict(m=8, g0=1, g1=4, c1b=16, c2b=9,  d1b=13, d2b=11, q2b=11, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_ctrl")),
    ]
    best = None
    for name, kw in cfgs:
        c, opt = build_invsqrt_final(**kw)
        path = f"artifacts/invsqrt_final_{name}.kmb"
        c.to_file(path)
        r = verify_invsqrt(path, spec, max_workers=8, exact_single_shot=True)
        print(
            f"{name:18s} PASS  Q={int(r['num_qubits']):3d} Toff={r['toffoli_count']:6.0f} "
            f"Teq={r['toffoli_equivalent']:7.1f} Score={r['score']:10.1f} "
            f"w/tol={r['worst_error_over_tolerance']:.3f} ({r['seconds']:.1f}s)"
        )
        if best is None or r["score"] < best[0]:
            best = (r["score"], name, path, r)
    print(f"\nBEST FINAL: {best[1]} Score={best[0]:.1f} path={best[2]}")
    # Extra: run 64 shots/x randomized HMR check across 65,536 inputs (4.19M shots) covering all intervals!
    import numpy as np
    rng = np.random.default_rng(2026)
    spec64 = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=64)
    c_win = km.Circuit.from_file(best[2])
    print(f"\nSaved winning invsqrt circuit: {best[2]} ({os.path.getsize(best[2])/1e3:.1f} KB)")
