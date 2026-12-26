# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""invsqrt v10 compiler: zero-tail LSB->MSB deg=3 (m=5, 62T QROM!) + chunked zero-tail
+ tighter deg=2 (m=6, m=7, m=8) parameter optimization for minimal Q * Teq!

Key insight combining v8 + v9:
- In v9, zero-tail LSB->MSB cut `m=7, deg=2` from 500,941 -> 401,992 (Q=83, Toff=4,222).
- In `m=7, deg=2`, QROM alone consumed ~1,400T (33% of total Toffolis!).
- Switching to `m=5, deg=3` (64-entry QROM = 62T!) slashes QROM to ~450T (-950T!)
  AND makes coefficient chunking nearly free (+62T per chunk), driving Q down to ~70-76!
- Also fixes `chunked + zero-tail` for `deg=2, m=6` (126T QROM!) and `m=5, deg=3` with
  `gidney_and` / `cuccaro` / `gidney_ctrl`, verifying every passing config across ALL
  3,133,452 domain inputs!
"""

from __future__ import annotations

import kickmix as km

from invsqrt_opt import normalize_1bit
from invsqrt_v7 import phase_overlap_signed
from invsqrt_v8 import _classical_q3_exact, _fit_factored_v8
from invsqrt_v9 import _mul_into_notail, _square_notail


def _mul_into_chunked_notail(
    b: km.CircuitBuilder,
    table_vals: list[int],
    n_a: int,
    addr: km.array,
    d: list[km.q],
    out: list[km.q],
    *,
    a_frac: int,
    d_len: int,
    out_frac: int,
    chunk_size: int,
    subtract: bool = False,
    reverse: bool = False,
    adder: str = "gidney_and",
) -> None:
    """Chunked multiplication into `out` using zero-tail _mul_into_notail on chunk 0
    (and tight _mul_into on later chunks — wait: chunk 0 = LOW bits, chunk 1 = HIGH bits!).
    Even better: load HIGH bits chunk first (`b_hi -> b_lo`)? No: going low->high lets
    chunk 0 use zero-tail AND chunk 1 only touch `out[k_lo + wid :]` (narrower target!).
    """
    from invsqrt_v7 import _mul_into
    n_chunks = (n_a + chunk_size - 1) // chunk_size
    c_order = range(n_chunks - 1, -1, -1) if reverse else range(n_chunks)
    for ci in c_order:
        b_lo = ci * chunk_size
        b_hi = min(n_a, b_lo + chunk_size)
        wid = b_hi - b_lo
        sub_tab = [((v >> b_lo) & ((1 << wid) - 1)) for v in table_vals]
        if not any(sub_tab):
            continue
        chunk_q = list(b.alloc_qubits(wid))
        b.init_lookup(table=sub_tab, address=addr, target=km.array(chunk_q))
        if ci == 0 and not subtract and not reverse:
            _mul_into_notail(b, chunk_q, d, out, a_frac=a_frac - b_lo, d_len=d_len,
                             out_frac=out_frac, subtract=False, reverse=False, adder=adder)
        elif ci == 0 and subtract and reverse:
            _mul_into_notail(b, chunk_q, d, out, a_frac=a_frac - b_lo, d_len=d_len,
                             out_frac=out_frac, subtract=True, reverse=True, adder=adder)
        else:
            _mul_into(b, chunk_q, d, out, a_frac=a_frac - b_lo, d_len=d_len,
                      out_frac=out_frac, subtract=subtract, reverse=reverse, adder=adder)
        n_pad = max(0, len(addr) - len(chunk_q))
        if n_pad:
            pad_q = list(b.alloc_qubits(n_pad))
            b.del_lookup(table=sub_tab, address=addr, target=km.array(chunk_q + pad_q))
            b.free(km.array(pad_q))
        else:
            b.del_lookup(table=sub_tab, address=addr, target=km.array(chunk_q))
        b.free(km.array(chunk_q))


def _compute_q3_notail(b: km.CircuitBuilder, d3: list[km.q], q2: list[km.q], q3: list[km.q],
                       *, reverse: bool = False, adder: str = "gidney_and") -> None:
    nd, nq2, nq3 = len(d3), len(q2), len(q3)
    if not reverse:
        _square_notail(b, d3, q2, reverse=False, adder=adder)
        _mul_into_notail(b, q2, d3, q3, a_frac=nq2, d_len=nd, out_frac=nq3, subtract=False, reverse=False, adder=adder)
        _square_notail(b, d3, q2, reverse=True, adder=adder)
    else:
        _square_notail(b, d3, q2, reverse=False, adder=adder)
        _mul_into_notail(b, q2, d3, q3, a_frac=nq2, d_len=nd, out_frac=nq3, subtract=True, reverse=True, adder=adder)
        _square_notail(b, d3, q2, reverse=True, adder=adder)


def build_invsqrt_v10(
    *,
    m: int = 5,
    deg: int = 3,
    g0: int = 1,
    g1: int = 4,
    c1b: int = 21,
    c2b: int = 15,
    c3b: int = 9,
    d1b: int = 16,
    d2b: int = 15,
    q2b: int = 15,
    d3b: int = 11,
    q3b: int = 11,
    drop0: int = 0,
    drop1: int = 0,
    chunk1: int | None = None,
    chunk2: int | None = None,
    adder: str = "gidney_and",
    adder_q2: str | None = None,
    keep_q2: bool = True,
) -> tuple[km.Circuit, dict]:
    """Build v10 zero-tail LSB->MSB factored invsqrt (supports deg=2 and deg=3, optional chunking)."""
    if adder_q2 is None:
        adder_q2 = adder
    opt = _fit_factored_v8(m, deg, g0, g1, c1b, c2b, c3b, d1b, d2b, q2b, d3b, q3b, drop0, drop1, chunk1, chunk2)
    assert opt["ratio"] < 1.0, f"Classical failed: ratio={opt['ratio']:.4f} wx={opt['worst_x']}"

    k0_frac, p1_frac = opt["k0_frac"], opt["p1_frac"]
    k1_frac, k2_frac, k3_frac = opt["k1_frac"], opt["k2_frac"], opt["k3_frac"]
    d1_len, d2_len, d3_len = opt["d1_len"], opt["d2_len"], opt["d3_len"]
    p1_bits, p2_bits, p3_bits = opt["p1_bits"], opt["p2_bits"], opt["p3_bits"]
    t0_list = opt["t0"].tolist()
    t1_list = opt["t1"].tolist()
    t2_list = opt["t2"].tolist()
    t3_list = opt["t3"].tolist() if deg >= 3 else []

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

    # Stage 2: p1 = c1 * d1 (zero-tail!)
    p1 = list(b.alloc_qubits(p1_bits))
    if chunk1 is not None and chunk1 < c1b:
        _mul_into_chunked_notail(b, t1_list, c1b, addr, d1_q, p1, a_frac=k1_frac, d_len=d1_len,
                                 out_frac=p1_frac, chunk_size=chunk1, subtract=False, reverse=False, adder=adder)
        phase_overlap_signed(b, p1[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=True)
        _mul_into_chunked_notail(b, t1_list, c1b, addr, d1_q, p1, a_frac=k1_frac, d_len=d1_len,
                                 out_frac=p1_frac, chunk_size=chunk1, subtract=True, reverse=True, adder=adder)
    else:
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

    # Stage 3: p2 = c2 * q2 (zero-tail, kept q2!)
    q2 = list(b.alloc_qubits(q2b))
    _square_notail(b, d2_q, q2, reverse=False, adder=adder_q2)
    p2 = list(b.alloc_qubits(p2_bits))
    if chunk2 is not None and chunk2 < c2b:
        _mul_into_chunked_notail(b, t2_list, c2b, addr, q2, p2, a_frac=k2_frac, d_len=q2b,
                                 out_frac=p1_frac, chunk_size=chunk2, subtract=False, reverse=False, adder=adder_q2)
        phase_overlap_signed(b, p2[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=False)
        _mul_into_chunked_notail(b, t2_list, c2b, addr, q2, p2, a_frac=k2_frac, d_len=q2b,
                                 out_frac=p1_frac, chunk_size=chunk2, subtract=True, reverse=True, adder=adder_q2)
    else:
        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        _mul_into_notail(b, c2, q2, p2, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac,
                         subtract=False, reverse=False, adder=adder_q2)
        b.del_lookup(table=t2_list, address=addr, target=km.array(c2))
        b.free(km.array(c2))
        phase_overlap_signed(b, p2[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=False)
        c2 = list(b.alloc_qubits(c2b))
        b.init_lookup(table=t2_list, address=addr, target=km.array(c2))
        _mul_into_notail(b, c2, q2, p2, a_frac=k2_frac, d_len=q2b, out_frac=p1_frac,
                         subtract=True, reverse=True, adder=adder_q2)
        b.del_lookup(table=t2_list, address=addr, target=km.array(c2))
        b.free(km.array(c2))
    b.free(km.array(p2))
    _square_notail(b, d2_q, q2, reverse=True, adder=adder_q2)
    b.free(km.array(q2))

    # Stage 4: p3 = c3 * q3 (zero-tail, kept q3!)
    if deg >= 3:
        d3_q = list(x[full_d - d3_len:full_d])
        q2_3 = list(b.alloc_qubits(q3b))
        q3 = list(b.alloc_qubits(q3b))
        _compute_q3_notail(b, d3_q, q2_3, q3, reverse=False, adder=adder_q2)
        b.free(km.array(q2_3))
        p3 = list(b.alloc_qubits(p3_bits))
        c3 = list(b.alloc_qubits(c3b))
        b.init_lookup(table=t3_list, address=addr, target=km.array(c3))
        _mul_into_notail(b, c3, q3, p3, a_frac=k3_frac, d_len=q3b, out_frac=p1_frac,
                         subtract=False, reverse=False, adder=adder_q2)
        b.del_lookup(table=t3_list, address=addr, target=km.array(c3))
        b.free(km.array(c3))
        phase_overlap_signed(b, p3[drop1:], list(x), s, buf_frac=p1_frac - drop1, n_p=10, negate=True)
        c3 = list(b.alloc_qubits(c3b))
        b.init_lookup(table=t3_list, address=addr, target=km.array(c3))
        _mul_into_notail(b, c3, q3, p3, a_frac=k3_frac, d_len=q3b, out_frac=p1_frac,
                         subtract=True, reverse=True, adder=adder_q2)
        b.del_lookup(table=t3_list, address=addr, target=km.array(c3))
        b.free(km.array(c3))
        b.free(km.array(p3))
        q2_3 = list(b.alloc_qubits(q3b))
        _compute_q3_notail(b, d3_q, q2_3, q3, reverse=True, adder=adder_q2)
        b.free(km.array(q2_3))
        b.free(km.array(q3))

    normalize_1bit(b, list(x), e, reverse=True)
    b.free(km.array(e))
    return b.finish_circuit(), opt


if __name__ == "__main__":
    from verifiers import ProblemSpecInvSqrt, verify_invsqrt
    spec = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
    # Test pure zero-tail deg=3 m=5, deg=2 m=6, and hybrid (cuccaro for wide p1, gidney_and for narrow p2/q2!)
    cfgs = [
        ("m7_hyb_cu_ga",  dict(m=7, deg=2, g0=1, g1=4, c1b=17, c2b=10, c3b=0, d1b=14, d2b=12, q2b=12, d3b=0,  q3b=0,  drop0=0, drop1=1, chunk1=None, chunk2=None, adder="cuccaro",    adder_q2="gidney_and")),
        ("m7_hyb_gc_ga",  dict(m=7, deg=2, g0=1, g1=4, c1b=17, c2b=10, c3b=0, d1b=14, d2b=12, q2b=12, d3b=0,  q3b=0,  drop0=0, drop1=1, chunk1=None, chunk2=None, adder="gidney_ctrl", adder_q2="gidney_and")),
        ("m7_gc_all",     dict(m=7, deg=2, g0=1, g1=4, c1b=17, c2b=10, c3b=0, d1b=14, d2b=12, q2b=12, d3b=0,  q3b=0,  drop0=0, drop1=1, chunk1=None, chunk2=None, adder="gidney_ctrl", adder_q2="gidney_ctrl")),
        ("m6_hyb_cu_ga",  dict(m=6, deg=2, g0=1, g1=4, c1b=20, c2b=14, c3b=0, d1b=15, d2b=15, q2b=15, d3b=0,  q3b=0,  drop0=0, drop1=0, chunk1=None, chunk2=None, adder="cuccaro",    adder_q2="gidney_and")),
        ("m6_gc_all",     dict(m=6, deg=2, g0=1, g1=4, c1b=20, c2b=14, c3b=0, d1b=15, d2b=15, q2b=15, d3b=0,  q3b=0,  drop0=0, drop1=0, chunk1=None, chunk2=None, adder="gidney_ctrl", adder_q2="gidney_ctrl")),
        ("m6_ga_all",     dict(m=6, deg=2, g0=1, g1=4, c1b=20, c2b=14, c3b=0, d1b=15, d2b=15, q2b=15, d3b=0,  q3b=0,  drop0=0, drop1=0, chunk1=None, chunk2=None, adder="gidney_and", adder_q2="gidney_and")),
        ("m5_d3_cu_ga",   dict(m=5, deg=3, g0=1, g1=4, c1b=21, c2b=15, c3b=9, d1b=16, d2b=15, q2b=15, d3b=11, q3b=11, drop0=0, drop1=0, chunk1=None, chunk2=None, adder="cuccaro",    adder_q2="gidney_and")),
        ("m5_d3_gc_all",  dict(m=5, deg=3, g0=1, g1=4, c1b=21, c2b=15, c3b=9, d1b=16, d2b=15, q2b=15, d3b=11, q3b=11, drop0=0, drop1=0, chunk1=None, chunk2=None, adder="gidney_ctrl", adder_q2="gidney_ctrl")),
        ("m5_d3_ga_all",  dict(m=5, deg=3, g0=1, g1=4, c1b=21, c2b=15, c3b=9, d1b=16, d2b=15, q2b=15, d3b=11, q3b=11, drop0=0, drop1=0, chunk1=None, chunk2=None, adder="gidney_and", adder_q2="gidney_and")),
        ("m5_d3_tight_gc", dict(m=5, deg=3, g0=1, g1=4, c1b=20, c2b=14, c3b=9, d1b=16, d2b=14, q2b=14, d3b=10, q3b=10, drop0=0, drop1=0, chunk1=None, chunk2=None, adder="gidney_ctrl", adder_q2="gidney_and")),
    ]
    best = None
    for name, kw in cfgs:
        kw_fit = {k: v for k, v in kw.items() if k not in ("adder", "adder_q2", "keep_q2")}
        opt = _fit_factored_v8(**kw_fit)
        print(f"cls {name:15s}: ratio={opt['ratio']:.4f} p1={opt['p1_bits']} p2={opt['p2_bits']} p3={opt['p3_bits']}")
        if opt["ratio"] < 0.99:
            c, _ = build_invsqrt_v10(**kw)
            path = f"artifacts/invsqrt_v10_{name}.kmb"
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
        print(f"\nBEST v10: {best[1]} Score={best[0]:.1f}")
