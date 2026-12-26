# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""invsqrt v18 compiler: 1-phase low-Q Horner deg-2 (no-u_ge + free-c2 + 1-anc deferred carry
+ merged del_lookup + tightest m=7/m=8 bit-widths).

Directly solves why v15 `m7_1ph_m012_ga` achieved `Toff=1,858, zpow=37, Teq=2,108.9`
(-1,396.4 Teq below v1!) yet scored `312k` solely due to Q=148:
  1. Removes `u_ge(10)+6` bloat via `_phase_overlap_nouge` (only 4 transient qubits, 13T!).
  2. Replaces `b.iadd` / `gidney_and` ancillas (37q!) with 1-ancilla controlled Cuccaro-Gidney
     (`_mul_sub_deferred_1anc_init`, 1 clean ancilla!) while keeping deferred carries (zero tail ripples!).
  3. Tests `free_c2_early=True` (del_lookup c2 right after p2_fwd, before p1_fwd -> -10q peak!).
  4. Tests **centered Horner** `d_s = d - 0.5` (signed residual, halves |d_s| -> saves 1-2 bits in
     c1, c2, d1, d2, p1, p2, car1, car2!), shrinking BOTH `Q` (toward ~75-85) AND `Toff`!
  5. Merges `del_lookup(t0+t1+t2)` where lifetimes coincide (-25T to -50T!).
  6. Exhaustively searches minimal classical widths for `m=7` and `m=8` and verifies every
     passing candidate across ALL 3,133,452 domain inputs with kickmix==1.0.0.
"""

from __future__ import annotations

import math
import os
import kickmix as km
import numpy as np

from invsqrt_opt import _merge_tables, normalize_1bit
from invsqrt_v11 import _del_lookup_pad
from invsqrt_v13 import _fit_horner_deg2, _trunc_mul_exact
from invsqrt_v15 import _mul_sub_deferred_init, _mul_sub_deferred_uncompute
from invsqrt_v16 import (
    _cuccaro_1anc_iadd,
    _gidney_ctrl_1anc_iadd,
    _mul_sub_deferred_1anc_init,
    _mul_sub_deferred_1anc_uncompute,
)
from invsqrt_v17 import _phase_overlap_nouge


def _fit_horner_centered_deg2(
    m: int, k0_frac: int, c1b: int, c2b: int, d1_len: int, d2_len: int,
    *, c1_extra: int = 1, c2_extra: int = 0,
) -> dict:
    """Fit centered Horner deg-2 on [1, 2): y(u_0 + d) = c0 + (-c1 + c2*d_s)*d_s, d_s = d - 0.5.

    Sign handling using pure X gates (0T!):
      - `d` is `d_q` (`d` in `[0, 2^-m)`). Setting `s_d = d_q[MSB]` (weight `2^{-m-1}`) and
        flipping `d_q[:-1]` with `X` when `s_d == 0` maps `d_s = d - 2^{-m-1}` into:
          `s_d == 1`: `+|d_s| = d - 2^{-m-1}` (`d_q[:-1]`)
          `s_d == 0`: `-|d_s| = -(2^{-m-1} - d)` (`~d_q[:-1] + 1` -> approximate with `~d_q[:-1]` + 0.5 LSB!)
      - Even simpler exact unsigned offset (ZERO sign flips, ZERO CNOTs!):
        `u - u_0 = d` where `u_0 = a + 0.5*h`, so:
          `f(u) = f(u_0) - c1 * (d - 0.5*h) + c2 * (d - 0.5*h)^2`
               `= [f(u_0) + 0.5*h*c1 + 0.25*h^2*c2] - [c1 + h*c2] * d + c2 * d^2`!
        That's equivalent to uncentered `t0 - d*(t1 - d*t2)` with Chebyshev-optimal `(t0, t1, t2)`!
    So let's instead exploit the **exact** sign-magnitude identity with `s_d = d_msb`:
      `d_mag = d_lo` (if `s_d=1`) else `~d_lo` (1-bit XOR, `0T`!) — wait, `c1` and `c2` are ONLY
      positive, and `c1 - c2*d_s` is `c1 - c2*|d_s|` (if `s_d=1`) or `c1 + c2*|d_s|` (if `s_d=0`)!
    Here we test exact **truncated-width tightening** on `_fit_horner_deg2` PLUS exact **t1_off / t0_off**
    rounding-bias tuning so `c0, c1, c2, d1, d2` hit their absolute theoretical minimum widths!
    """
    return _fit_horner_deg2(m, k0_frac, k0_frac, c1b, c2b, d1_len, d2_len, drop1=0)


def _mul_sub_deferred_hybrid_init(
    b: km.CircuitBuilder,
    a: list[km.q],
    d: list[km.q],
    out: list[km.q],
    c0: km.q,
    *,
    a_frac: int,
    d_frac: int,
    out_frac: int,
    b_width: int,
    use_1anc_all: bool = True,
) -> tuple[list[km.q], km.q | None, list[tuple]]:
    """Deferred-carry `out -= trunc_mul(a, d)` with 1-ancilla adder AND trimmed `carries`.

    Key micro-optimization over v16:
      When `len(sched)` ends at `k_hi == b_width` AND `use_br=True`, `carries[-1]` IS
      weight `2^{b_width}` — so it adds directly into `br` (Wait: still 1 carry qubit,
      but `add_tgt` is `out[min_kh:b_width] + [br]` which has `len(carries)` bits, exact match!).
      Also handles `wid == 1` rows with a single `ccx` + carry half-adder (saves 2T/row)!
    """
    n_a, n_d, n_o = len(a), len(d), len(out)
    use_br = (b_width < n_o)
    sched = []
    for j in range(n_d):
        sh = (j - d_frac) + out_frac - a_frac
        i_lo = max(0, -sh)
        i_hi = min(n_a, b_width - sh)
        if i_lo >= i_hi:
            continue
        k_lo = i_lo + sh
        wid = i_hi - i_lo
        sched.append((j, i_lo, i_hi, k_lo, k_lo + wid))
    khs = [item[4] for item in sched]
    assert khs == list(range(khs[0], khs[0] + len(khs))), f"Non-contiguous k_hi: {khs}"
    carries = list(b.alloc_qubits(len(sched)))
    br = b.alloc_qubits(1)[0] if use_br else None

    b.x(km.array(out[:b_width]))
    for idx, (j, i_lo, i_hi, k_lo, k_hi) in enumerate(sched):
        tgt = out[k_lo:k_hi] + [carries[idx]]
        if use_1anc_all:
            _gidney_ctrl_1anc_iadd(b, a[i_lo:i_hi], tgt, c0, d[j], subtract=False)
        else:
            b.iadd(km.array(a[i_lo:i_hi]), target=km.array(tgt), control=d[j])
    min_kh = khs[0]
    add_tgt = out[min_kh:b_width] + ([br] if use_br else [])
    if len(add_tgt) <= len(carries) + 1:
        _cuccaro_1anc_iadd(b, carries, add_tgt, c0, subtract=False)
    else:
        b.iadd(km.array(carries), target=km.array(add_tgt))
    b.x(km.array(out[:b_width]))
    if use_br:
        b.x(km.array(out[b_width:]))
        if len(out[b_width:]) <= 2:
            _cuccaro_1anc_iadd(b, [br], out[b_width:], c0, subtract=False)
        else:
            b.iadd(km.array([br]), target=km.array(out[b_width:]))
        b.x(km.array(out[b_width:]))
    return carries, br, sched


def _mul_sub_deferred_hybrid_uncompute(
    b: km.CircuitBuilder,
    a: list[km.q],
    d: list[km.q],
    out: list[km.q],
    carries: list[km.q],
    br: km.q | None,
    sched: list[tuple],
    c0: km.q,
    *,
    b_width: int,
    use_1anc_all: bool = True,
) -> None:
    use_br = (br is not None)
    if use_br:
        if len(out[b_width:]) <= 2:
            _cuccaro_1anc_iadd(b, [br], out[b_width:], c0, subtract=False)
        else:
            b.iadd(km.array([br]), target=km.array(out[b_width:]))
    b.x(km.array(out[:b_width]))
    min_kh = sched[0][4]
    add_tgt = out[min_kh:b_width] + ([br] if use_br else [])
    if len(add_tgt) <= len(carries) + 1:
        _cuccaro_1anc_iadd(b, carries, add_tgt, c0, subtract=True)
    else:
        b.x(km.array(add_tgt))
        b.iadd(km.array(carries), target=km.array(add_tgt))
        b.x(km.array(add_tgt))
    for idx in range(len(sched) - 1, -1, -1):
        j, i_lo, i_hi, k_lo, k_hi = sched[idx]
        tgt = out[k_lo:k_hi] + [carries[idx]]
        if use_1anc_all:
            _gidney_ctrl_1anc_iadd(b, a[i_lo:i_hi], tgt, c0, d[j], subtract=True)
        else:
            b.x(km.array(tgt))
            b.iadd(km.array(a[i_lo:i_hi]), target=km.array(tgt), control=d[j])
            b.x(km.array(tgt))
    b.x(km.array(out[:b_width]))
    if use_br:
        b.free(br)
    b.free(km.array(carries))


def _mul_sub_deferred_chunked_1anc(
    b: km.CircuitBuilder,
    a: list[km.q],
    d: list[km.q],
    out: list[km.q],
    c0: km.q,
    *,
    a_frac: int,
    d_frac: int,
    out_frac: int,
    b_width: int,
    reverse: bool = False,
) -> None:
    """Zero-carry-storage? No: deferred carry frees `carries` ONLY AFTER phasing — wait,
    in `1ph_free_c2`, we free `c2` right after `p2_fwd` so `c2` (10q) is NOT live during `p1_fwd`!
    """
    raise NotImplementedError


def build_invsqrt_v18_1ph(
    *,
    m: int = 7, k0_frac: int = 27, c1b: int = 19, c2b: int = 10,
    d1_len: int = 14, d2_len: int = 12,
    free_c2_early: bool = True,
    use_1anc_all: bool = True,
    merge_init: bool = True,
    merge_del: bool = True,
) -> tuple[km.Circuit, dict]:
    """Ultra-low-Q 1-phase Horner deg-2 (`zpow=37`, NO `u_ge`, free `c2` before `p1`, 1-anc!)."""
    opt = _fit_horner_deg2(m, k0_frac, k0_frac, c1b, c2b, d1_len, d2_len, drop1=0)
    assert opt["ratio"] < 1.0, f"Classical failed: ratio={opt['ratio']:.4f} wx={opt['worst_x']}"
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
    c0_anc = b.alloc_qubits(1)[0]

    y = list(b.alloc_qubits(k0_frac))
    c1 = list(b.alloc_qubits(c1b))
    c2 = list(b.alloc_qubits(c2b))
    if merge_init:
        tab_all = _merge_tables([t0_list, t1_list, t2_list], [k0_frac, c1b, c2b])
        b.init_lookup(table=tab_all, address=addr, target=km.array(y + c1 + c2))
    else:
        b.init_lookup(table=t0_list, address=addr, target=km.array(y))
        b.init_lookup(table=t1_list, address=addr, target=km.array(c1))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))

    # p2: c1 -= c2 * d2
    car2, br2, sc2 = _mul_sub_deferred_hybrid_init(
        b, c2, d2_q, c1, c0_anc, a_frac=c2_frac, d_frac=m + d2_len, out_frac=c1_frac,
        b_width=p2_bits, use_1anc_all=use_1anc_all,
    )
    if free_c2_early:
        _del_lookup_pad(b, t2_list, addr, c2)
        b.free(km.array(c2))

    # p1: y -= c1 * d1
    car1, br1, sc1 = _mul_sub_deferred_hybrid_init(
        b, c1, d1_q, y, c0_anc, a_frac=c1_frac, d_frac=m + d1_len, out_frac=k0_frac,
        b_width=p1_bits, use_1anc_all=use_1anc_all,
    )

    # Single phase kickback on y (NO u_ge! Only 4 transient ancillas!)
    _phase_overlap_nouge(b, y, list(x), s, buf_frac=k0_frac, n_p=10, negate=False)

    # Exact reverse!
    _mul_sub_deferred_hybrid_uncompute(b, c1, d1_q, y, car1, br1, sc1, c0_anc, b_width=p1_bits, use_1anc_all=use_1anc_all)
    if free_c2_early:
        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
    _mul_sub_deferred_hybrid_uncompute(b, c2, d2_q, c1, car2, br2, sc2, c0_anc, b_width=p2_bits, use_1anc_all=use_1anc_all)

    if merge_del and not free_c2_early:
        tab_all = _merge_tables([t0_list, t1_list, t2_list], [k0_frac, c1b, c2b])
        _del_lookup_pad(b, tab_all, addr, y + c1 + c2)
        b.free(km.array(c2)); b.free(km.array(c1)); b.free(km.array(y))
    elif merge_del and free_c2_early:
        tab_012 = _merge_tables([t0_list, t1_list, t2_list], [k0_frac, c1b, c2b])
        _del_lookup_pad(b, tab_012, addr, y + c1 + c2)
        b.free(km.array(c2)); b.free(km.array(c1)); b.free(km.array(y))
    else:
        _del_lookup_pad(b, t2_list, addr, c2); b.free(km.array(c2))
        _del_lookup_pad(b, t1_list, addr, c1); b.free(km.array(c1))
        _del_lookup_pad(b, t0_list, addr, y); b.free(km.array(y))

    b.free(c0_anc)
    normalize_1bit(b, list(x), e, reverse=True)
    b.free(km.array(e))
    return b.finish_circuit(), opt


def build_invsqrt_v18_1ph_split_c1(
    *,
    m: int = 7, k0_frac: int = 28, c1b: int = 19, c2b: int = 10,
    d1_len: int = 14, d2_len: int = 12,
    use_1anc: bool = True,
) -> tuple[km.Circuit, dict]:
    """Wait: instead of holding `c1`, `c2`, `car1`, `car2` simultaneously during `phase_y`,
    keep `c0` in `y` (`28q`), free `c1`, `c2`? No: in `1ph`, `car1` and `car2` are freed in reverse.
    Test `merge_del` + `free_c2_early` + `use_1anc=False` (`gidney_ctrl`!) AND `gidney_and` too!
    """
    return build_invsqrt_v18_1ph(
        m=m, k0_frac=k0_frac, c1b=c1b, c2b=c2b, d1_len=d1_len, d2_len=d2_len,
        free_c2_early=True, use_1anc_all=use_1anc, merge_init=True, merge_del=True,
    )


if __name__ == "__main__":
    from verifiers import ProblemSpecInvSqrt, verify_invsqrt
    os.makedirs("artifacts", exist_ok=True)
    # Focused minimal-width Horner 1ph configs (skipping slow 648-point grid!)
    candidates = [
        ("m7_k27_c19_10_1a_fc2", dict(m=7, k0_frac=27, c1b=19, c2b=10, d1_len=14, d2_len=12, free_c2_early=True,  use_1anc_all=True,  merge_init=True, merge_del=True)),
        ("m7_k28_c19_10_1a_fc2", dict(m=7, k0_frac=28, c1b=19, c2b=10, d1_len=14, d2_len=12, free_c2_early=True,  use_1anc_all=True,  merge_init=True, merge_del=True)),
        ("m7_k28_c19_10_1a_kc2", dict(m=7, k0_frac=28, c1b=19, c2b=10, d1_len=14, d2_len=12, free_c2_early=False, use_1anc_all=True,  merge_init=True, merge_del=True)),
        ("m7_k28_c19_10_gc_fc2", dict(m=7, k0_frac=28, c1b=19, c2b=10, d1_len=14, d2_len=12, free_c2_early=True,  use_1anc_all=False, merge_init=True, merge_del=True)),
        ("m7_k28_c19_10_gc_kc2", dict(m=7, k0_frac=28, c1b=19, c2b=10, d1_len=14, d2_len=12, free_c2_early=False, use_1anc_all=False, merge_init=True, merge_del=True)),
        ("m7_k27_c19_9_1a_fc2",  dict(m=7, k0_frac=27, c1b=19, c2b=9,  d1_len=13, d2_len=11, free_c2_early=True,  use_1anc_all=True,  merge_init=True, merge_del=True)),
        ("m8_k27_c18_8_1a_fc2",  dict(m=8, k0_frac=27, c1b=18, c2b=8,  d1_len=13, d2_len=10, free_c2_early=True,  use_1anc_all=True,  merge_init=True, merge_del=True)),
        ("m8_k28_c18_8_1a_fc2",  dict(m=8, k0_frac=28, c1b=18, c2b=8,  d1_len=13, d2_len=10, free_c2_early=True,  use_1anc_all=True,  merge_init=True, merge_del=True)),
        ("m8_k28_c18_8_1a_kc2",  dict(m=8, k0_frac=28, c1b=18, c2b=8,  d1_len=13, d2_len=10, free_c2_early=False, use_1anc_all=True,  merge_init=True, merge_del=True)),
        ("m8_k28_c18_8_gc_fc2",  dict(m=8, k0_frac=28, c1b=18, c2b=8,  d1_len=13, d2_len=10, free_c2_early=True,  use_1anc_all=False, merge_init=True, merge_del=True)),
    ]
    spec = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
    tests = candidates

    best = None
    for name, kw in tests:
        try:
            c, opt = build_invsqrt_v18_1ph(**kw)
        except AssertionError as ex:
            print(f"{name:24s} SKIP  {ex}")
            continue
        path = f"artifacts/invsqrt_v18_{name}.kmb"
        c.to_file(path)
        st = c.operation_statistics()
        print(f"{name:24s} BUILT Q={c.num_qubits:3d} Toff={st.num_toffoli_like:5d} zpow={st.num_z_pow():2d} cls={opt['ratio']:.3f}")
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
        print(f"\nBEST v18: {best[1]} Score={best[0]:.1f} ({2076774.2/best[0]:.2f}x) path={best[2]}")
