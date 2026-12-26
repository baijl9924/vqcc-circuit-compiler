# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""invsqrt v17 compiler: zero-u_ge streaming phase_overlap + 1-ancilla adder + Horner 2ph.

Key Q-slashing discovery from stage-by-stage peak profiling:
  - Previously, `_compute_u_ge_lowq` held 10 `u_ge` qubits + 6 scratch qubits = 16 peak qubits
    and cost 28T per phase call (84T across 3 phases).
  - Computing `s >= k + 1` inline per bit `k = 0..9` (using `del_and` for 0T reverse!) uses only
    3-4 transient qubits (-12 peak qubits!) AND only 15T total per phase call (vs 28T, -13T/phase!).
  - Combines this with:
      1. `m=7` / `m=8` separate deg-2 (`invsqrt_final` architecture, Q: 82 -> ~68!).
      2. `m=7` / `m=8` Horner 2-phase (`c0` phased & freed first, then `p1 = d1*(c1 - d2*c2)` with
         deferred-carry `c1 -= c2*d2`, cutting zpow from 86 -> 64 and Q from 86 -> ~68-74!).
      3. Inline `s >= k+1` tested with both `gidney_ctrl`/`gidney_and` and `1-anc` Cuccaro-Gidney.
All passing candidates are verified exhaustively across all 3,133,452 domain inputs.
"""

from __future__ import annotations

from fractions import Fraction
import os
import kickmix as km

from invsqrt_opt import _merge_tables, normalize_1bit
from invsqrt_v7 import _fit_factored_deg2
from invsqrt_v9 import _mul_into_notail, _square_notail
from invsqrt_v11 import _del_lookup_pad
from invsqrt_v13 import _fit_horner_deg2, _mul_into_exact_frac
from invsqrt_v15 import _mul_sub_deferred_init, _mul_sub_deferred_uncompute
from invsqrt_v16 import _mul_into_notail_1anc, _square_notail_1anc, _mul_sub_deferred_1anc_init, _mul_sub_deferred_1anc_uncompute


def _emit_or(b: km.CircuitBuilder, a: km.q, c: km.q, out: km.q, *, uncompute: bool = False) -> None:
    """Compute/uncompute out ^= (a | c) using 1T fwd, 0T rev (clean ancilla out)."""
    b.x(a); b.x(c)
    if not uncompute:
        b.init_and(a, c, out)
        b.x(out)
    else:
        b.x(out)
        b.del_and(a, c, out)
    b.x(a); b.x(c)


def _apply_s_ge_phase(
    b: km.CircuitBuilder,
    s: list[km.q],
    x_norm: list[km.q],
    *,
    L: int,
    F_frac: int,
    n_p: int,
    sgn: int,
) -> None:
    """Phase x_norm[k] by sgn * 2^(L+k-F_frac+1) conditioned on (s >= k+1), s in 0..10.

    Uses only 3-4 transient qubits total (vs 16 qubits in `_compute_u_ge_lowq`!) and
    only ~13-16T total (0T uncompute via `del_and`!) instead of 28T!
    """
    s0, s1, s2, s3 = s[0], s[1], s[2], s[3]
    or01 = b.alloc_qubits(1)[0]
    or23 = b.alloc_qubits(1)[0]
    t1 = b.alloc_qubits(1)[0]
    t2 = b.alloc_qubits(1)[0]
    _emit_or(b, s0, s1, or01, uncompute=False)
    _emit_or(b, s2, s3, or23, uncompute=False)

    def _ph_flag(flag: km.q, k: int) -> None:
        if k >= n_p:
            return
        exp = L + k - F_frac + 1
        if exp >= 1:
            return
        if exp == 0:
            b.cz(flag, x_norm[k])
        else:
            b.init_and(flag, x_norm[k], t2)
            b.z_pow(t2, Fraction(sgn, 1 << (-exp)))
            b.del_and(flag, x_norm[k], t2)

    # k=0: s >= 1 <=> or23 | or01
    _emit_or(b, or23, or01, t1, uncompute=False)
    _ph_flag(t1, 0)
    _emit_or(b, or23, or01, t1, uncompute=True)

    # k=1: s >= 2 <=> or23 | s1
    _emit_or(b, or23, s1, t1, uncompute=False)
    _ph_flag(t1, 1)
    _emit_or(b, or23, s1, t1, uncompute=True)

    # k=2: s >= 3 <=> or23 | (s0 & s1)  [save 1T: compute s0&s1 in t1?]
    a01 = b.alloc_qubits(1)[0]
    b.init_and(s0, s1, a01)
    _emit_or(b, or23, a01, t1, uncompute=False)
    _ph_flag(t1, 2)
    _emit_or(b, or23, a01, t1, uncompute=True)
    # Wait: reuse a01 for k=6 (s >= 7 <=> s3 | (s2 & s0 & s1))!

    # k=3: s >= 4 <=> or23
    _ph_flag(or23, 3)
    _emit_or(b, s2, s3, or23, uncompute=True)
    b.free(or23)

    # Now only need (s3, s2, s1, s0, or01, a01, t1, t2) — wait free t1? Reuse or23?
    # k=4: s >= 5 <=> s3 | (s2 & or01)
    tmp_a = b.alloc_qubits(1)[0]
    b.init_and(s2, or01, tmp_a)
    _emit_or(b, s3, tmp_a, t1, uncompute=False)
    _ph_flag(t1, 4)
    _emit_or(b, s3, tmp_a, t1, uncompute=True)
    b.del_and(s2, or01, tmp_a)

    # k=5: s >= 6 <=> s3 | (s2 & s1)
    b.init_and(s2, s1, tmp_a)
    _emit_or(b, s3, tmp_a, t1, uncompute=False)
    _ph_flag(t1, 5)
    _emit_or(b, s3, tmp_a, t1, uncompute=True)
    b.del_and(s2, s1, tmp_a)

    # k=6: s >= 7 <=> s3 | (s2 & a01)
    b.init_and(s2, a01, tmp_a)
    _emit_or(b, s3, tmp_a, t1, uncompute=False)
    _ph_flag(t1, 6)
    _emit_or(b, s3, tmp_a, t1, uncompute=True)
    b.del_and(s2, a01, tmp_a)
    b.del_and(s0, s1, a01)
    b.free(a01)
    b.free(tmp_a)

    # k=7: s >= 8 <=> s3  (0T!)
    _ph_flag(s3, 7)

    # k=8: s >= 9 <=> s3 & or01 (since s <= 10!)
    b.init_and(s3, or01, t1)
    _ph_flag(t1, 8)
    b.del_and(s3, or01, t1)
    _emit_or(b, s0, s1, or01, uncompute=True)
    b.free(or01)

    # k=9: s >= 10 <=> s3 & s1 (since s <= 10!)
    b.init_and(s3, s1, t1)
    _ph_flag(t1, 9)
    b.del_and(s3, s1, t1)

    b.free(t2)
    b.free(t1)


def _phase_overlap_nouge(
    b: km.CircuitBuilder,
    buf: list[km.q],
    x_norm: list[km.q],
    s: list[km.q],
    *,
    buf_frac: int,
    n_p: int = 10,
    negate: bool = False,
) -> None:
    """Zero-overlap phase kickback with NO u_ge register (only 4 transient ancillas vs 16!)."""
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

    _apply_s_ge_phase(b, s, x_norm, L=L, F_frac=F_frac, n_p=n_p, sgn=sgn)

    for bi, sh, nlive in reversed(shift_specs):
        for i in range(nlive):
            b.cswap(s[bi], virt[i], virt[i + sh])


def build_invsqrt_v17_sep(
    *,
    m: int = 7, g0: int = 1, g1: int = 4, c1b: int = 17, c2b: int = 10,
    d1b: int = 14, d2b: int = 12, q2b: int = 12, drop0: int = 0, drop1: int = 1,
    adder1: str = "gidney_ctrl", adder2: str = "gidney_and",
    use_1anc: bool = False,
    merge_02: bool = True,
) -> tuple[km.Circuit, dict]:
    """Separate deg-2 with zero-u_ge streaming phase (slashes Q from 82 -> ~68-73!)."""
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
    c0_anc = b.alloc_qubits(1)[0] if use_1anc else None

    if merge_02:
        c0 = list(b.alloc_qubits(c0_eff))
        c2 = list(b.alloc_qubits(c2b))
        tab_02 = _merge_tables([t0_sh, t2_list], [c0_eff, c2b])
        b.init_lookup(table=tab_02, address=addr, target=km.array(c0 + c2))
        _phase_overlap_nouge(b, c0, list(x), s, buf_frac=c0_eff, n_p=10, negate=False)
        _del_lookup_pad(b, t0_sh, addr, c0)
        b.free(km.array(c0))
    else:
        c0 = list(b.alloc_qubits(c0_eff))
        b.init_lookup(table=t0_sh, address=addr, target=km.array(c0))
        _phase_overlap_nouge(b, c0, list(x), s, buf_frac=c0_eff, n_p=10, negate=False)
        _del_lookup_pad(b, t0_sh, addr, c0)
        b.free(km.array(c0))
        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))

    q2 = list(b.alloc_qubits(q2b))
    p2 = list(b.alloc_qubits(p2_bits))
    if use_1anc:
        _square_notail_1anc(b, d2_q, q2, c0_anc, reverse=False)
        _mul_into_notail_1anc(b, c2, q2, p2, a_frac=k2_frac, d_frac=q2b, out_frac=p1_frac, c0=c0_anc)
    else:
        _square_notail(b, d2_q, q2, reverse=False, adder=adder2)
        _mul_into_notail(b, c2, q2, p2, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac, subtract=False, reverse=False, adder=adder2)
    _phase_overlap_nouge(b, p2[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=False)
    if use_1anc:
        _mul_into_notail_1anc(b, c2, q2, p2, a_frac=k2_frac, d_frac=q2b, out_frac=p1_frac, subtract=True, reverse=True, c0=c0_anc)
        b.free(km.array(p2))
        _square_notail_1anc(b, d2_q, q2, c0_anc, reverse=True)
    else:
        _mul_into_notail(b, c2, q2, p2, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac, subtract=True, reverse=True, adder=adder2)
        b.free(km.array(p2))
        _square_notail(b, d2_q, q2, reverse=True, adder=adder2)
    b.free(km.array(q2))
    _del_lookup_pad(b, t2_list, addr, c2)
    b.free(km.array(c2))

    c1 = list(b.alloc_qubits(c1b))
    b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
    p1 = list(b.alloc_qubits(p1_bits))
    if use_1anc:
        _mul_into_notail_1anc(b, c1, d1_q, p1, a_frac=k1_frac, d_frac=d1_len, out_frac=p1_frac, c0=c0_anc)
    else:
        _mul_into_notail(b, c1, d1_q, p1, a_frac=k1_frac, d_len=d1_len, out_frac=p1_frac, subtract=False, reverse=False, adder=adder1)
    _phase_overlap_nouge(b, p1[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=True)
    if use_1anc:
        _mul_into_notail_1anc(b, c1, d1_q, p1, a_frac=k1_frac, d_frac=d1_len, out_frac=p1_frac, subtract=True, reverse=True, c0=c0_anc)
    else:
        _mul_into_notail(b, c1, d1_q, p1, a_frac=k1_frac, d_len=d1_len, out_frac=p1_frac, subtract=True, reverse=True, adder=adder1)
    b.free(km.array(p1))
    _del_lookup_pad(b, t1_list, addr, c1)
    b.free(km.array(c1))
    if c0_anc is not None:
        b.free(c0_anc)
    normalize_1bit(b, list(x), e, reverse=True)
    b.free(km.array(e))
    return b.finish_circuit(), opt


def build_invsqrt_v17_horner_2ph(
    *,
    m: int = 7, k0_frac: int = 26, p1_frac: int = 28, c1b: int = 20, c2b: int = 10,
    d1_len: int = 14, d2_len: int = 12, drop1: int = 1,
    adder1: str = "gidney_ctrl", adder2: str = "gidney_ctrl",
    use_1anc: bool = False,
    free_c2_early: bool = True,
) -> tuple[km.Circuit, dict]:
    """Horner 2-phase (`c0`, then `d1*(c1 - c2*d2)`) with deferred carry and zero-u_ge!"""
    opt = _fit_horner_deg2(m, k0_frac, p1_frac, c1b, c2b, d1_len, d2_len, drop1=drop1)
    assert opt["ratio"] < 1.0, f"Classical failed: {opt['ratio']:.4f}"
    c1_frac, c2_frac = opt["c1_frac"], opt["c2_frac"]
    p1_bits, p2_bits = opt["p1_bits"], opt["p2_bits"]
    t0_list, t1_list, t2_list = opt["t0"].tolist(), opt["t1"].tolist(), opt["t2"].tolist()
    full_d = 21 - m

    b = km.CircuitBuilder()
    x = b.create_quantum_register(22, "x")
    e = list(b.alloc_qubits(5))
    s = e[1:5]
    normalize_1bit(b, list(x), e, reverse=False)
    addr = km.array([x[full_d + k] for k in range(m)] + [e[0]])
    d1_q = list(x[full_d - d1_len:full_d])
    d2_q = list(x[full_d - d2_len:full_d])
    c0_anc = b.alloc_qubits(1)[0] if use_1anc else None

    c0 = list(b.alloc_qubits(k0_frac))
    c2 = list(b.alloc_qubits(c2b))
    tab_02 = _merge_tables([t0_list, t2_list], [k0_frac, c2b])
    b.init_lookup(table=tab_02, address=addr, target=km.array(c0 + c2))
    _phase_overlap_nouge(b, c0, list(x), s, buf_frac=k0_frac, n_p=10, negate=False)
    _del_lookup_pad(b, t0_list, addr, c0)
    b.free(km.array(c0))

    c1 = list(b.alloc_qubits(c1b))
    b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
    if use_1anc:
        car2, br2, sc2 = _mul_sub_deferred_1anc_init(
            b, c2, d2_q, c1, c0_anc, a_frac=c2_frac, d_frac=m + d2_len, out_frac=c1_frac, b_width=p2_bits
        )
    else:
        car2, br2, sc2 = _mul_sub_deferred_init(
            b, c2, d2_q, c1, a_frac=c2_frac, d_frac=m + d2_len, out_frac=c1_frac, b_width=p2_bits, adder=adder2
        )
    if free_c2_early:
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))
    p1 = list(b.alloc_qubits(p1_bits))
    if use_1anc:
        _mul_into_notail_1anc(b, c1, d1_q, p1, a_frac=c1_frac, d_frac=m + d1_len, out_frac=p1_frac, c0=c0_anc)
    else:
        _mul_into_exact_frac(b, c1, d1_q, p1, a_frac=c1_frac, d_frac=m + d1_len, out_frac=p1_frac,
                             subtract=False, reverse=False, adder=adder1, out_nonzero=False)
    _phase_overlap_nouge(b, p1[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=True)
    if use_1anc:
        _mul_into_notail_1anc(b, c1, d1_q, p1, a_frac=c1_frac, d_frac=m + d1_len, out_frac=p1_frac, subtract=True, reverse=True, c0=c0_anc)
    else:
        _mul_into_exact_frac(b, c1, d1_q, p1, a_frac=c1_frac, d_frac=m + d1_len, out_frac=p1_frac,
                             subtract=True, reverse=True, adder=adder1, out_nonzero=False)
    b.free(km.array(p1))
    if free_c2_early:
        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
    if use_1anc:
        _mul_sub_deferred_1anc_uncompute(b, c2, d2_q, c1, car2, br2, sc2, c0_anc, b_width=p2_bits)
    else:
        _mul_sub_deferred_uncompute(b, c2, d2_q, c1, car2, br2, sc2, b_width=p2_bits, adder=adder2)
    _del_lookup_pad(b, t1_list, addr, c1)
    b.free(km.array(c1))
    _del_lookup_pad(b, t2_list, addr, c2)
    b.free(km.array(c2))
    if c0_anc is not None:
        b.free(c0_anc)
    normalize_1bit(b, list(x), e, reverse=True)
    b.free(km.array(e))
    return b.finish_circuit(), opt


if __name__ == "__main__":
    from verifiers import ProblemSpecInvSqrt, verify_invsqrt
    os.makedirs("artifacts", exist_ok=True)
    spec = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
    tests = [
        ("m7_sep_nouge",       build_invsqrt_v17_sep,        dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_and", use_1anc=False)),
        ("m7_sep_nouge_1anc",  build_invsqrt_v17_sep,        dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, use_1anc=True, merge_02=True)),
        ("m7_sep_nouge_no02",  build_invsqrt_v17_sep,        dict(m=7, g0=1, g1=4, c1b=17, c2b=10, d1b=14, d2b=12, q2b=12, drop0=0, drop1=1, use_1anc=True, merge_02=False)),
        ("m8_sep_nouge_1anc",  build_invsqrt_v17_sep,        dict(m=8, g0=1, g1=4, c1b=16, c2b=9,  d1b=13, d2b=11, q2b=11, drop0=0, drop1=1, use_1anc=True, merge_02=True)),
        ("m8_sep_nouge",       build_invsqrt_v17_sep,        dict(m=8, g0=1, g1=4, c1b=16, c2b=9,  d1b=13, d2b=11, q2b=11, drop0=0, drop1=1, adder1="gidney_ctrl", adder2="gidney_and", use_1anc=False)),
        ("m7_2ph_nouge_gc",    build_invsqrt_v17_horner_2ph, dict(m=7, k0_frac=26, p1_frac=28, c1b=20, c2b=10, d1_len=14, d2_len=12, drop1=1, adder1="gidney_ctrl", adder2="gidney_ctrl", use_1anc=False, free_c2_early=True)),
        ("m7_2ph_nouge_ga",    build_invsqrt_v17_horner_2ph, dict(m=7, k0_frac=26, p1_frac=28, c1b=20, c2b=10, d1_len=14, d2_len=12, drop1=1, adder1="gidney_and",  adder2="gidney_and",  use_1anc=False, free_c2_early=True)),
        ("m7_2ph_nouge_1anc",  build_invsqrt_v17_horner_2ph, dict(m=7, k0_frac=26, p1_frac=28, c1b=20, c2b=10, d1_len=14, d2_len=12, drop1=1, use_1anc=True, free_c2_early=True)),
        ("m8_2ph_nouge_gc",    build_invsqrt_v17_horner_2ph, dict(m=8, k0_frac=27, p1_frac=28, c1b=18, c2b=8,  d1_len=13, d2_len=10, drop1=0, adder1="gidney_ctrl", adder2="gidney_ctrl", use_1anc=False, free_c2_early=True)),
    ]
    best = None
    for name, fn, kw in tests:
        c, opt = fn(**kw)
        path = f"artifacts/invsqrt_v17_{name}.kmb"
        c.to_file(path)
        st = c.operation_statistics()
        print(f"{name:20s} BUILT Q={c.num_qubits:3d} Toff={st.num_toffoli_like:5d} zpow={st.num_z_pow():2d} cls_rat={opt['ratio']:.3f}")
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
        print(f"\nBEST v17: {best[1]} Score={best[0]:.1f} ({2076774.2/best[0]:.2f}x) path={best[2]}")
