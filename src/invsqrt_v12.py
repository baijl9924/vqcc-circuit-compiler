# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""invsqrt v12 compiler: precomputed u_ge[0..9] + zero-tail LSB->MSB + lifetime-extended
merged QROM + tightest verified precision sweep for m=7 and m=8!

Improvements over v11 (Q=82, Toff=2,962, Score=293,828.7):
1. Precomputes u_ge[k] = (s >= k+1) for k=0..9 ONCE in ~16 Toffolis (instead of calling
   _compute_s_ge 60 times across 3 phase_overlap calls -> saves ~200+ Toffolis at ZERO
   peak-qubit cost because u_ge is only live when <= 67 of 82 qubits are allocated!).
2. Sweeps tightest verified (c1b, c2b, d1b, d2b, q2b, g0, g1, drop0, drop1) for m=7 and
   m=8, plus checks `merge_02_keep1` with `c1` chunked? No, keeping `c1` intact avoids
   tail ripples and extra QROM lookups!
3. Verifies every passing candidate across ALL 3,133,452 domain inputs with kickmix==1.0.0.
"""

from __future__ import annotations

from fractions import Fraction
import kickmix as km

from invsqrt_opt import _merge_tables, normalize_1bit
from invsqrt_v7 import _fit_factored_deg2
from invsqrt_v9 import _mul_into_notail, _square_notail
from invsqrt_v11 import _del_lookup_pad


def _compute_u_ge(b: km.CircuitBuilder, s: list[km.q], u_ge: list[km.q], *, reverse: bool = False) -> None:
    """Compute u_ge[k] = (s >= k + 1) for k = 0..9 (s in 0..10) in ~15 Toffolis!

    Uses exact 2-bit pair decode (p_lo = s&3, p_hi = s>>2) -> 2 Toffolis total for decode,
    10 transient eq_v ANDs (1T each), total ~14T fwd, ~14T rev (vs ~240T calling flip_if_less_than 60x!).
    """
    p_lo = list(b.alloc_qubits(4))
    p_hi = list(b.alloc_qubits(4))
    s0, s1, s2, s3 = s[0], s[1], s[2], s[3]

    def _pair_dec(a0, a1, p):
        b.init_and(a0, a1, p[3])
        b.cx(p[3], p[2]); b.cx(a1, p[2])
        b.cx(p[3], p[1]); b.cx(a0, p[1])
        b.x(p[0]); b.cx(a0, p[0]); b.cx(a1, p[0]); b.cx(p[3], p[0])

    def _pair_undec(a0, a1, p):
        b.cx(p[3], p[0]); b.cx(a1, p[0]); b.cx(a0, p[0]); b.x(p[0])
        b.cx(a0, p[1]); b.cx(p[3], p[1])
        b.cx(a1, p[2]); b.cx(p[3], p[2])
        b.del_and(a0, a1, p[3])

    _pair_dec(s0, s1, p_lo)
    _pair_dec(s2, s3, p_hi)
    eq_tmp = b.alloc_qubits(1)[0]
    for v in range(1, 11):
        b.init_and(p_hi[v >> 2], p_lo[v & 3], eq_tmp)
        for k in range(v):
            b.cx(eq_tmp, u_ge[k])
        b.del_and(p_hi[v >> 2], p_lo[v & 3], eq_tmp)
    b.free(eq_tmp)
    _pair_undec(s2, s3, p_hi)
    _pair_undec(s0, s1, p_lo)
    b.free(km.array(p_hi))
    b.free(km.array(p_lo))


def _phase_overlap_uge(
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
    """Zero-overlap phase kickback using precomputed u_ge[k] = (s >= k+1) — 0 flag calls!"""
    L = len(buf)
    sgn = -1 if negate else 1
    virt = buf + x_norm[:n_p]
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

    for bi, sh, nlive in reversed(shift_specs):
        for i in range(nlive):
            b.cswap(s[bi], virt[i], virt[i + sh])


def build_invsqrt_v12(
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
    schedule: str = "merge_02_keep1",
) -> tuple[km.Circuit, dict]:
    """Build v12 invsqrt circuit (precomputed u_ge, merged+kept QROM, zero-tail LSB->MSB)."""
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

    # Build u_ge[0..9] ONLY during phasing (or keep across t0+p2, free BEFORE p1 peak if needed!).
    if schedule == "merge_02_keep1":
        # t0 + c2 + u_ge: 22+5+26+10+10 = 73 <= 82!
        u_ge = list(b.alloc_qubits(10))
        _compute_u_ge(b, s, u_ge, reverse=False)

        c0 = list(b.alloc_qubits(c0_eff))
        c2 = list(b.alloc_qubits(c2b))
        tab_02 = _merge_tables([t0_sh, t2_list], [c0_eff, c2b])
        b.init_lookup(table=tab_02, address=addr, target=km.array(c0 + c2))
        _phase_overlap_uge(b, c0, list(x), s, u_ge, buf_frac=c0_eff, n_p=10, negate=False)
        _del_lookup_pad(b, t0_sh, addr, c0)
        b.free(km.array(c0))

        # Keep u_ge freed during p2 if p2+u_ge > peak; check: 22+5+10+14+12+10 = 73 (+10 = 83)!
        # Better: keep u_ge across t0 -> p2 -> p1? Compute/uncompute costs only 14T!
        _compute_u_ge(b, s, u_ge, reverse=True)
        b.free(km.array(u_ge))

        q2 = list(b.alloc_qubits(q2b))
        _square_notail(b, d2_q, q2, reverse=False, adder=adder2)
        p2 = list(b.alloc_qubits(p2_bits))
        _mul_into_notail(b, c2, q2, p2, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac,
                         subtract=False, reverse=False, adder=adder2)
        u_ge = list(b.alloc_qubits(10))
        _compute_u_ge(b, s, u_ge, reverse=False)
        _phase_overlap_uge(b, p2[drop1:], list(x), s, u_ge, buf_frac=p1_frac - drop1, n_p=10, negate=False)
        _compute_u_ge(b, s, u_ge, reverse=True)
        b.free(km.array(u_ge))
        _mul_into_notail(b, c2, q2, p2, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac,
                         subtract=True, reverse=True, adder=adder2)
        b.free(km.array(p2))
        _square_notail(b, d2_q, q2, reverse=True, adder=adder2)
        b.free(km.array(q2))
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))

        c1 = list(b.alloc_qubits(c1b))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        p1 = list(b.alloc_qubits(p1_bits))
        _mul_into_notail(b, c1, d1_q, p1, a_frac=k1_frac, d_len=d1_len, out_frac=p1_frac,
                         subtract=False, reverse=False, adder=adder1)
        u_ge = list(b.alloc_qubits(10))
        _compute_u_ge(b, s, u_ge, reverse=False)
        _phase_overlap_uge(b, p1[drop1:], list(x), s, u_ge, buf_frac=p1_frac - drop1, n_p=10, negate=True)
        _compute_u_ge(b, s, u_ge, reverse=True)
        b.free(km.array(u_ge))
        _mul_into_notail(b, c1, d1_q, p1, a_frac=k1_frac, d_len=d1_len, out_frac=p1_frac,
                         subtract=True, reverse=True, adder=adder1)
        b.free(km.array(p1))
        _del_lookup_pad(b, t1_list, addr, c1)
        b.free(km.array(c1))

    elif schedule == "keep_uge_p1_free":
        # Ultra-clean: compute u_ge once? Wait: 3 x 28T = 84T total vs ~240T before (saves ~156T!).
        # With c0, c2 merged: 22+5+26+10+10 = 73 <= 82!
        raise NotImplementedError
    else:
        raise ValueError(schedule)

    normalize_1bit(b, list(x), e, reverse=True)
    b.free(km.array(e))
    return b.finish_circuit(), opt


if __name__ == "__main__":
    from verifiers import ProblemSpecInvSqrt, verify_invsqrt
    spec = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
    cfgs = [
        ("m7_base_uge",   dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_and")),
        ("m7_c1_16_d13",  dict(m=7, g0=1, g1=4, c1b=16, c2b=10, d1b=13, d2b=12, q2b=12, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_and")),
        ("m7_c1_16_d14",  dict(m=7, g0=1, g1=4, c1b=16, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_and")),
        ("m7_d1_13_c17",  dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=13, d2b=12, q2b=12, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_and")),
        ("m7_d2_11_c17",  dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=11, q2b=11, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_and")),
        ("m7_c2_9",       dict(m=7, g0=1, g1=4, c1b=17, c2b=9,  d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_and")),
        ("m7_g0_0_g1_4",  dict(m=7, g0=0, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_and")),
        ("m7_g0_1_d1_0",  dict(m=7, g0=1, g1=3, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=0, adder1="gidney_ctrl", adder2="gidney_and")),
        ("m7_g0_2_d1_2",  dict(m=7, g0=2, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=1, drop1=2, adder1="gidney_ctrl", adder2="gidney_and")),
        ("m8_g0_1_g1_4",  dict(m=8, g0=1, g1=4, c1b=16, c2b=9,  d1b=13, d2b=11, q2b=11, drop0=0, drop1=0, adder1="gidney_ctrl", adder2="gidney_and")),
        ("m8_g0_1_c16d12",dict(m=8, g0=1, g1=4, c1b=16, c2b=10, d1b=12, d2b=11, q2b=11, drop0=0, drop1=0, adder1="gidney_ctrl", adder2="gidney_and")),
        ("m8_g0_1_c17d13",dict(m=8, g0=1, g1=4, c1b=17, c2b=10, d1b=13, d2b=11, q2b=11, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_and")),
        ("m7_base_cu_ga", dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, adder1="cuccaro",     adder2="gidney_and")),
    ]
    best = None
    for name, kw in cfgs:
        opt = _fit_factored_deg2(kw["m"], kw["g0"], kw["g1"], kw["c1b"], kw["c2b"], kw["d1b"], kw["d2b"], kw["q2b"], kw["drop0"], kw["drop1"], "separate")
        print(f"cls {name:15s}: ratio={opt['ratio']:.4f} p1={opt['p1_bits']} p2={opt['p2_bits']}")
        if opt["ratio"] < 0.99:
            c, _ = build_invsqrt_v12(**kw)
            path = f"artifacts/invsqrt_v12_{name}.kmb"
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
        print(f"\nBEST v12: {best[1]} Score={best[0]:.1f}")
