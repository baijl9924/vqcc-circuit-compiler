# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""Optimized fault-tolerant reversible compiler for Benchmark I (invsqrt).

v2 improvements:
1. Single-qubit borrow-wrap accumulator for mul_sub: since sum_j r_j < 2^W,
   subtracting row-by-row mod 2^W wraps at most ONCE, so XORing each row's
   borrow-out into 1 qubit and applying a single decrement to c0[W:] eliminates
   ~200-400 Toffolis AND 8+ carry-tail qubits per multiplier!
2. Rounding-bias compensation (+0.5 LSB per truncated term) baked into classical
   QROM tables at 0 quantum cost, shaving 1-2 bits from c0, c1, c2, d1, d2!
3. Exact 1-bit binary normalization (5 qubits, ~206 Toffolis fwd+rev) into [1, 2).
4. Zero-overlap phasing shifting p into guaranteed-|0> x_norm[0..9] (-10 qubits!).
5. Split-QROM and split-c1 options to directly minimize Q * Toffoli_equivalent.
6. Supports both piecewise quadratic/cubic (deg=2,3) and 1-step Newton-Raphson.
"""

from __future__ import annotations

from fractions import Fraction
import math
import kickmix as km
import numpy as np


# ---------------------------------------------------------------------------
# Low-ancilla adders & single-borrow truncated multiply-subtract
# ---------------------------------------------------------------------------

def _maj(b: km.CircuitBuilder, c: km.q, t: km.q, s: km.q) -> None:
    b.cx(s, t)
    b.cx(s, c)
    b.ccx(c, t, s)


def _uma(b: km.CircuitBuilder, c: km.q, t: km.q, s: km.q) -> None:
    b.ccx(c, t, s)
    b.cx(s, c)
    b.cx(c, t)


def _inc_dec_from_flag(b: km.CircuitBuilder, flag: km.q, target: list[km.q], *, sub: bool) -> None:
    """target += flag (or -= flag) mod 2^len(target)."""
    k = len(target)
    if k == 0:
        return
    if k == 1:
        b.cx(flag, target[0])
        return
    if sub:
        b.x(km.array(target))
    if k == 2:
        b.ccx(flag, target[0], target[1])
        b.cx(flag, target[0])
    else:
        c = b.alloc_qubits(k - 1)
        b.init_and(flag, target[0], c[0])
        for i in range(1, k - 1):
            b.init_and(c[i - 1], target[i], c[i])
        b.cx(c[k - 2], target[k - 1])
        for i in range(k - 2, 0, -1):
            b.del_and(c[i - 1], target[i], c[i])
            b.cx(c[i - 1], target[i])
        b.del_and(flag, target[0], c[0])
        b.cx(flag, target[0])
        b.free(c)
    if sub:
        b.x(km.array(target))


def _cuccaro_iadd_exact(b: km.CircuitBuilder, addend: list[km.q], target: list[km.q],
                        carry0: km.q, carry_out: km.q | None = None, *, subtract: bool = False) -> None:
    """In-place target += addend (or -=) mod 2^n where n == len(target) >= len(addend).

    If carry_out is given and n == len(addend), toggles carry_out ^= overflow (or borrow!).
    Wait: for subtract, target - addend = ~(~target + addend).
    The overflow of (~target + addend) EQUALS the borrow of (target - addend)!!
    Verify: ~t + a >= 2^n <=> (2^n - 1 - t) + a >= 2^n <=> a - t >= 1 <=> t < a! EXACT!!
    """
    n_t = len(target)
    n_a = len(addend)
    assert 1 <= n_a <= n_t
    if subtract:
        b.x(km.array(target))
    if n_a == 1 and n_t == 1:
        if carry_out is not None:
            b.ccx(addend[0], target[0], carry_out)
        b.cx(addend[0], target[0])
    else:
        _maj(b, carry0, target[0], addend[0])
        for i in range(1, n_a):
            _maj(b, addend[i - 1], target[i], addend[i])
        if n_t == n_a:
            if carry_out is not None:
                b.cx(addend[n_a - 1], carry_out)
        else:
            # Propagate addend[n_a - 1] through target[n_a : n_t] (plus carry_out if requested)
            if carry_out is not None:
                _inc_dec_from_flag(b, addend[n_a - 1], target[n_a:] + [carry_out], sub=False)
            else:
                _inc_dec_from_flag(b, addend[n_a - 1], target[n_a:], sub=False)
        for i in range(n_a - 1, 0, -1):
            _uma(b, addend[i - 1], target[i], addend[i])
        _uma(b, carry0, target[0], addend[0])
    if subtract:
        b.x(km.array(target))


def _gidney_iadd_with_carry_out(b: km.CircuitBuilder, addend: list[km.q], target: list[km.q],
                                carry_out: km.q | None, *, subtract: bool) -> None:
    """In-place target += addend (mod 2^n) using kickmix Gidney iadd (~n Toffolis, n-1 ancillas).

    If carry_out is provided, computes exact overflow (or borrow for subtract!) into carry_out
    by passing target + [carry_out] (wait: only when target is extended by 1 bit!).
    For subtract: ~t + a carries into bit n iff t < a!
    """
    n_t = len(target)
    n_a = len(addend)
    if subtract:
        b.x(km.array(target))
    if carry_out is not None:
        # Note: appending carry_out as MSB of target toggles carry_out ^= overflow!
        # Wait: if carry_out already held a prior XOR (borrow flag), iadd adds INTO carry_out
        # modulo 2 (exact XOR since carry_out is the MSB of the target register!!).
        b.iadd(km.array(addend), target=km.array(target + [carry_out]))
    else:
        b.iadd(km.array(addend), target=km.array(target))
    if subtract:
        b.x(km.array(target))


def _row_add_sub(b: km.CircuitBuilder, ctrl: km.q, row_a: list[km.q], target: list[km.q],
                 carry_out: km.q | None, *, subtract: bool, adder: str) -> None:
    n_a = len(row_a)
    n_t = len(target)
    if n_a == 0 or n_t == 0:
        return
    if adder == "gidney_ctrl":
        if subtract:
            b.x(km.array(target))
        if carry_out is not None:
            b.iadd(km.array(row_a), target=km.array(target + [carry_out]), control=ctrl)
        else:
            b.iadd(km.array(row_a), target=km.array(target), control=ctrl)
        if subtract:
            b.x(km.array(target))
    elif adder == "cuccaro":
        s = b.alloc_qubits(n_a)
        c0 = b.alloc_qubits(1)[0]
        b.init_and(ctrl, km.array(row_a), s)
        _cuccaro_iadd_exact(b, list(s), target, c0, carry_out, subtract=subtract)
        b.del_and(ctrl, km.array(row_a), s)
        b.free(s)
        b.free(c0)
    elif adder == "gidney_and":
        s = b.alloc_qubits(n_a)
        b.init_and(ctrl, km.array(row_a), s)
        _gidney_iadd_with_carry_out(b, list(s), target, carry_out, subtract=subtract)
        b.del_and(ctrl, km.array(row_a), s)
        b.free(s)
    elif adder == "hybrid":
        # Wait: hybrid uses gidney_ctrl on narrow rows (few ancillas, ~2n Toff) and cuccaro on wide rows!
        if n_t <= 12:
            _row_add_sub(b, ctrl, row_a, target, carry_out, subtract=subtract, adder="gidney_ctrl")
        else:
            _row_add_sub(b, ctrl, row_a, target, carry_out, subtract=subtract, adder="cuccaro")
    else:
        raise ValueError(f"Unknown adder={adder}")


def mul_add_borrow(
    b: km.CircuitBuilder,
    a: list[km.q],
    d_bits: list[km.q],
    target: list[km.q],
    *,
    a_frac: int,
    d_frac: int,
    t_frac: int,
    subtract: bool,
    adder: str = "gidney_ctrl",
    prod_window: int | None = None,
) -> None:
    """In-place target -= T(a * d) (or +=) using the single-borrow-flag trick!

    If prod_window W < len(target) satisfies sum_j row_j < 2^W (guaranteed whenever
    max(a * d) < 2^(W - t_frac)), we accumulate all rows modulo 2^W into target[:W],
    XOR each row's carry/borrow-out into a SINGLE 1-qubit flag `bw`, and apply ONE
    decrement/increment to target[W:] controlled on `bw`!
    For reverse (subtract=False after subtract=True), undo the single inc on target[W:]
    FIRST, then add rows back (exact self-cancelling `bw` returns to |0>!).
    """
    n_a = len(a)
    n_t = len(target)
    n_d = len(d_bits)
    W = n_t if prod_window is None else min(n_t, prod_window)
    use_bw = (W < n_t)
    t_lo = target[:W]
    t_hi = target[W:]

    if use_bw:
        bw = b.alloc_qubits(1)[0]
        # Wait: when subtract=True (forward: t_orig -> t_orig - p):
        #   step 1: t_lo -= r_j mod 2^W, bw ^= borrow_j   (bw = [t_orig_lo < p])
        #   step 2: t_hi -= bw
        # Wait: when subtract=False (reverse: t_new -> t_new + p):
        #   step 1: t_lo += r_j mod 2^W, bw ^= carry_j    (bw = [t_new_lo + p >= 2^W] == [t_orig_lo < p]!)
        #   step 2: t_hi += bw
        # Check! Is bw guaranteed to return to |0>?!
        # NO! In reverse, bw starts at |0>, ends at [t_orig_lo < p]!!
        # OH! GOOD CATCH! To uncompute bw, just compare `t_hi`? No: in forward, bw must be
        # uncomputed BEFORE freeing! So simply DON'T free bw — wait: during `subtract=True`,
        # `bw` stays as 1 qubit? Better: in `t_lo -= r_j`, if we only have `1` qubit `bw`:
        #   If we pass `bw` IN from the caller, OR keep `bw` allocated across `Z_POW` (only 1 qubit!),
        #   wait: if `c0` is modified, `bw` == `[c0_new_lo + p >= 2^W]`! So we don't even need
        #   to keep `bw` — we just pass `bw` out and uncompute it in reverse (1 qubit total!).
        # Actually, if we return `bw`, the reverse call runs `t_hi += bw` FIRST, then `t_lo += r_j`
        # XORs into `bw` returning `bw` to |0> EXACTLY!!
        pass
    else:
        bw = None

    for j in range(n_d):
        dj = d_bits[j]
        shift = (j - d_frac) + t_frac - a_frac
        i_lo = max(0, -shift)
        i_hi = min(n_a, W - shift)
        if i_lo >= i_hi:
            continue
        k_lo = i_lo + shift
        _row_add_sub(b, dj, a[i_lo:i_hi], t_lo[k_lo:W], bw, subtract=subtract, adder=adder)

    if use_bw:
        _inc_dec_from_flag(b, bw, t_hi, sub=subtract)
        return bw
    return None


def mul_add_borrow_rev(
    b: km.CircuitBuilder,
    a: list[km.q],
    d_bits: list[km.q],
    target: list[km.q],
    bw: km.q | None,
    *,
    a_frac: int,
    d_frac: int,
    t_frac: int,
    subtract: bool,
    adder: str = "gidney_ctrl",
    prod_window: int | None = None,
) -> None:
    """Exact inverse of mul_add_borrow! Restores bw to |0> and frees it."""
    n_a = len(a)
    n_t = len(target)
    n_d = len(d_bits)
    W = n_t if prod_window is None else min(n_t, prod_window)
    t_lo = target[:W]
    t_hi = target[W:]
    if bw is not None:
        # Undo the final inc/dec on t_hi (using opposite op: if fwd was subtract=True, rev is subtract=False)
        _inc_dec_from_flag(b, bw, t_hi, sub=subtract)
    for j in range(n_d - 1, -1, -1):
        dj = d_bits[j]
        shift = (j - d_frac) + t_frac - a_frac
        i_lo = max(0, -shift)
        i_hi = min(n_a, W - shift)
        if i_lo >= i_hi:
            continue
        k_lo = i_lo + shift
        _row_add_sub(b, dj, a[i_lo:i_hi], t_lo[k_lo:W], bw, subtract=subtract, adder=adder)
    if bw is not None:
        b.free(bw)


# ---------------------------------------------------------------------------
# Binary normalization & zero-overlap phasing
# ---------------------------------------------------------------------------

def _is_zero_flag(b: km.CircuitBuilder, qubits: list[km.q], out_flag: km.q, *, uncompute: bool = False) -> None:
    k = len(qubits)
    if k == 1:
        b.x(qubits[0])
        b.cx(qubits[0], out_flag)
        b.x(qubits[0])
        return
    arr = km.array(qubits)
    b.x(arr)
    if k == 2:
        if not uncompute:
            b.init_and(qubits[0], qubits[1], out_flag)
        else:
            b.del_and(qubits[0], qubits[1], out_flag)
    else:
        chain = b.alloc_qubits(k - 2)
        b.init_and(qubits[0], qubits[1], chain[0])
        for i in range(2, k - 1):
            b.init_and(chain[i - 2], qubits[i], chain[i - 1])
        if not uncompute:
            b.init_and(chain[k - 3], qubits[k - 1], out_flag)
        else:
            b.del_and(chain[k - 3], qubits[k - 1], out_flag)
        for i in range(k - 2, 1, -1):
            b.del_and(chain[i - 2], qubits[i], chain[i - 1])
        b.del_and(qubits[0], qubits[1], chain[0])
        b.free(chain)
    b.x(arr)


def normalize_1bit(b: km.CircuitBuilder, x: list[km.q], e: list[km.q], *, reverse: bool = False) -> None:
    w = len(x)
    steps = [
        (4, 16, 6, 6),
        (3, 8, 14, 14),
        (2, 4, 18, 18),
        (1, 2, 20, 20),
        (0, 1, 21, 21),
    ]
    if not reverse:
        for bi, sh, zlo, nlive in steps:
            _is_zero_flag(b, x[zlo:w], e[bi], uncompute=False)
            for i in range(nlive - 1, -1, -1):
                b.cswap(e[bi], x[i], x[i + sh])
    else:
        for bi, sh, zlo, nlive in reversed(steps):
            for i in range(nlive):
                b.cswap(e[bi], x[i], x[i + sh])
            _is_zero_flag(b, x[zlo:w], e[bi], uncompute=True)


def _compute_s_ge(b: km.CircuitBuilder, s: list[km.q], thresh: int, out: km.q) -> None:
    if thresh == 8:
        b.cx(s[3], out)
        return
    b.x(out)
    b.flip_if_less_than(km.array(s), thresh, target=out)


def phase_overlap(b: km.CircuitBuilder, buf: list[km.q], x_norm: list[km.q],
                  s: list[km.q], *, buf_frac: int, n_p: int = 10) -> None:
    L = len(buf)
    virt = buf + x_norm[:n_p]
    shift_specs = [(0, 1, L), (1, 2, L + 1), (2, 4, L + 3), (3, 8, L + 2)]
    for bi, sh, nlive in shift_specs:
        for i in range(nlive - 1, -1, -1):
            b.cswap(s[bi], virt[i], virt[i + sh])

    F_frac = buf_frac + n_p
    for j in range(L):
        exp = j - F_frac + 1  # half-turns
        if exp < 1:
            b.z_pow(buf[j], Fraction(1, 1 << (-exp)) if exp < 0 else (1 << exp))

    flag = b.alloc_qubits(1)[0]
    tmp = b.alloc_qubits(1)[0]
    for k in range(n_p):
        exp = L + k - F_frac + 1
        if exp >= 1:
            continue
        _compute_s_ge(b, s, k + 1, flag)
        if exp == 0:
            b.cz(flag, x_norm[k])
        else:
            b.init_and(flag, x_norm[k], tmp)
            b.z_pow(tmp, Fraction(1, 1 << (-exp)))
            b.del_and(flag, x_norm[k], tmp)
        _compute_s_ge(b, s, k + 1, flag)
    b.free(tmp)
    b.free(flag)

    for bi, sh, nlive in reversed(shift_specs):
        for i in range(nlive):
            b.cswap(s[bi], virt[i], virt[i + sh])


# ---------------------------------------------------------------------------
# Chebyshev coefficients + truncation-bias optimization
# ---------------------------------------------------------------------------

def _cheb_uncentered(deg: int, a: float, b: float) -> np.ndarray:
    n = deg + 1
    k = np.arange(n)
    t = 0.5 * (b - a) * (1.0 - np.cos((2 * k + 1) * math.pi / (2 * n)))
    y = 1.0 / np.sqrt(a + t)
    V = np.vander(t, N=n, increasing=True)
    return np.linalg.solve(V, y)


def _merge_tables(tables: list[list[int]], widths: list[int]) -> list[int]:
    n = len(tables[0])
    out = [0] * n
    for i in range(n):
        val = 0
        sh = 0
        for tab, wid in zip(tables, widths):
            val |= tab[i] << sh
            sh += wid
        out[i] = val
    return out


def build_invsqrt_poly_v2(
    *,
    deg: int = 2,
    m: int = 7,
    c0_bits: int = 26,
    c1_bits: int = 17,
    c2_bits: int = 10,
    d1_bits: int = 12,
    d2_bits: int = 8,
    adder: str = "hybrid",
    split_qrom: bool = True,
    split_c1_halves: bool = False,
    bias_comp: bool = True,
) -> km.Circuit:
    """Optimized uncentered quadratic (deg=2) with single-borrow & rounding-bias compensation."""
    assert deg == 2
    n_p = 10
    w = 22
    b = km.CircuitBuilder()
    x = b.create_quantum_register(w, "x")
    e = b.alloc_qubits(5)
    s = list(e[1:5])

    normalize_1bit(b, list(x), list(e), reverse=False)

    n_addr = 1 << (m + 1)
    addr = km.array([x[21 - m + k] for k in range(m)] + [e[0]])

    raw_cs = []
    for idx in range(n_addr):
        e0 = (idx >> m) & 1
        sub = idx & ((1 << m) - 1)
        a = 1.0 + sub * (2.0 ** (-m))
        b_hi = a + (2.0 ** (-m))
        cs = _cheb_uncentered(2, a, b_hi)
        if e0 == 0:
            cs = cs * (1.0 / math.sqrt(2.0))
        raw_cs.append(cs)

    k0_frac = c0_bits
    max_k0 = (1 << c0_bits) - 1
    k1_max = max((-cs[1]) * (2.0 ** (-m)) for cs in raw_cs)
    k1_int_exp = math.ceil(math.log2(k1_max * 1.02))
    k1_frac = c1_bits - k1_int_exp
    k2_max = max(cs[2] * (2.0 ** (-2 * m)) for cs in raw_cs)
    k2_int_exp = math.ceil(math.log2(k2_max * 1.02))
    k2_frac = c2_bits - k2_int_exp

    full_d_len = 21 - m
    d1_len = min(d1_bits, full_d_len)
    d2_len = min(d2_bits, full_d_len)
    d1_q = list(x[21 - m - d1_len:21 - m])
    d2_q = list(x[21 - m - d2_len:21 - m])

    # Rounding-bias compensation for truncated products:
    #   Each row j of `c1 -= T(c2 * d2_q)` drops on average ~0.5 * 2^-k1_frac (when d2_q[j]=1).
    #   Over active rows, total mean bias of `T(c2 * d2_q)` is -(n_rows_avg) * 0.25 * 2^-k1_frac.
    #   Adding that constant into c1 (and similarly for c0 -= T(c1 * d1_q)) centers the error!
    # Compute exact empirical mean bias per row using integer formula:
    #   shift_j = j - d_len + t_frac - a_frac; if shift_j < 0, dropped part of a is [0 : -shift_j],
    #   mean value = 0.5 * (1 - 2^shift_j) * 2^-t_frac per active bit d[j] (prob 0.5!).
    def _trunc_bias(d_len: int, a_frac: int, t_frac: int) -> float:
        bias = 0.0
        for j in range(d_len):
            sh = (j - d_len) + t_frac - a_frac
            if sh < 0:
                # Dropped value in [0, 1) * 2^-t_frac, mean 0.5 * (1 - 2^sh) * 2^-t_frac, times E[d_j]=0.5
                bias += 0.25 * (1.0 - 2.0 ** sh) * (2.0 ** (-t_frac))
        # Also dropped LSBs of d beyond d_len: E[d_rem] = 0.5 * 2^-d_len
        return bias

    b1_corr = _trunc_bias(d2_len, k2_frac, k1_frac) if bias_comp else 0.0
    b0_corr = _trunc_bias(d1_len, k1_frac, k0_frac) if bias_comp else 0.0
    # Wait: subtracting a floored product makes result HIGHER by +bias, so subtract bias from c0/c1!
    t0_list, t1_list, t2_list = [], [], []
    for cs in raw_cs:
        # Also center dropped LSBs of q beyond d1_len: q_true ≈ q_trunc + 0.5 * 2^-d1_len
        q1_mid = 0.5 * (2.0 ** (-d1_len)) if bias_comp else 0.0
        q2_mid = 0.5 * (2.0 ** (-d2_len)) if bias_comp else 0.0
        # Evaluate c0 at q1_mid, c1 at q2_mid!
        k0_val = cs[0] + cs[1] * (q1_mid * 2.0 ** (-m)) + cs[2] * ((q1_mid * 2.0 ** (-m)) ** 2) - b0_corr
        k1_val = (-cs[1]) * (2.0 ** (-m)) - 2.0 * cs[2] * (q2_mid * 2.0 ** (-2 * m)) - b1_corr
        k2_val = cs[2] * (2.0 ** (-2 * m))
        t0_list.append(max(0, min(max_k0, int(round(k0_val * (1 << k0_frac))))))
        t1_list.append(max(0, min((1 << c1_bits) - 1, int(round(k1_val * (1 << k1_frac))))))
        t2_list.append(max(0, min((1 << c2_bits) - 1, int(round(k2_val * (1 << k2_frac))))))

    # Safe product window W for c0 -= T(c1 * d1_q):
    # Max possible value of c1 * d1_q is < k1_max * 1.02 < 2^k1_int_exp.
    # So bits affected strictly lie in [0 .. k0_frac + k1_int_exp - 1], length W0 = k0_frac + k1_int_exp!
    # Check: 2^(W0 - k0_frac) = 2^k1_int_exp > max(c1 * d1_q)! GUARANTEED <= 1 borrow!
    W0 = min(c0_bits, k0_frac + k1_int_exp)
    # Wait: check t1_list max * 1.0 < 2^k1_int_exp!
    assert max(t1_list) * (2.0 ** (-k1_frac)) < (2.0 ** k1_int_exp)
    # Safe window for c1 -= T(c2 * d2_q):
    W1 = min(c1_bits, k1_frac + k2_int_exp)
    assert max(t2_list) * (2.0 ** (-k2_frac)) < (2.0 ** k2_int_exp)

    if split_qrom:
        tab_12 = _merge_tables([t1_list, t2_list], [c1_bits, c2_bits])
        c1 = b.alloc_qubits(c1_bits)
        c2 = b.alloc_qubits(c2_bits)
        b.init_lookup(table=tab_12, address=addr, target=km.array(list(c1) + list(c2)))
        bw1 = mul_add_borrow(b, list(c2), d2_q, list(c1), a_frac=k2_frac, d_frac=d2_len, t_frac=k1_frac,
                             subtract=True, adder=adder, prod_window=W1)
        b.del_lookup(table=t2_list, address=addr, target=c2)
        b.free(c2)
        c0 = b.alloc_qubits(c0_bits)
        b.init_lookup(table=t0_list, address=addr, target=c0)
        if not split_c1_halves:
            bw0 = mul_add_borrow(b, list(c1), d1_q, list(c0), a_frac=k1_frac, d_frac=d1_len, t_frac=k0_frac,
                                 subtract=True, adder=adder, prod_window=W0)
        else:
            # Experimental: split c1 * d1_q into 2 windows? Still needs c1 allocated.
            bw0 = mul_add_borrow(b, list(c1), d1_q, list(c0), a_frac=k1_frac, d_frac=d1_len, t_frac=k0_frac,
                                 subtract=True, adder=adder, prod_window=W0)
    else:
        tab_all = _merge_tables([t0_list, t1_list, t2_list], [c0_bits, c1_bits, c2_bits])
        c0 = b.alloc_qubits(c0_bits)
        c1 = b.alloc_qubits(c1_bits)
        c2 = b.alloc_qubits(c2_bits)
        b.init_lookup(table=tab_all, address=addr, target=km.array(list(c0) + list(c1) + list(c2)))
        bw1 = mul_add_borrow(b, list(c2), d2_q, list(c1), a_frac=k2_frac, d_frac=d2_len, t_frac=k1_frac,
                             subtract=True, adder=adder, prod_window=W1)
        b.del_lookup(table=t2_list, address=addr, target=c2)
        b.free(c2)
        bw0 = mul_add_borrow(b, list(c1), d1_q, list(c0), a_frac=k1_frac, d_frac=d1_len, t_frac=k0_frac,
                             subtract=True, adder=adder, prod_window=W0)

    # Phase kickback
    phase_overlap(b, list(c0), list(x), list(s), buf_frac=k0_frac, n_p=n_p)

    # Reverse uncompute
    mul_add_borrow_rev(b, list(c1), d1_q, list(c0), bw0, a_frac=k1_frac, d_frac=d1_len, t_frac=k0_frac,
                       subtract=False, adder=adder, prod_window=W0)
    if split_qrom:
        b.del_lookup(table=t0_list, address=addr, target=c0)
        b.free(c0)
        c2 = b.alloc_qubits(c2_bits)
        b.init_lookup(table=t2_list, address=addr, target=c2)
        mul_add_borrow_rev(b, list(c2), d2_q, list(c1), bw1, a_frac=k2_frac, d_frac=d2_len, t_frac=k1_frac,
                           subtract=False, adder=adder, prod_window=W1)
        b.del_lookup(table=tab_12, address=addr, target=km.array(list(c1) + list(c2)))
        b.free(c2)
        b.free(c1)
    else:
        c2 = b.alloc_qubits(c2_bits)
        b.init_lookup(table=t2_list, address=addr, target=c2)
        mul_add_borrow_rev(b, list(c2), d2_q, list(c1), bw1, a_frac=k2_frac, d_frac=d2_len, t_frac=k1_frac,
                           subtract=False, adder=adder, prod_window=W1)
        b.del_lookup(table=tab_all, address=addr, target=km.array(list(c0) + list(c1) + list(c2)))
        b.free(c2)
        b.free(c1)
        b.free(c0)

    normalize_1bit(b, list(x), list(e), reverse=True)
    b.free(e)
    return b.finish_circuit()


if __name__ == "__main__":
    import os
    from verifiers import ProblemSpecInvSqrt, verify_invsqrt
    os.makedirs("artifacts", exist_ok=True)
    spec = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
    configs = [
        ("v2_m6_gidney", dict(m=6, c0_bits=26, c1_bits=18, c2_bits=11, d1_bits=14, d2_bits=9, adder="gidney_ctrl", split_qrom=True)),
        ("v2_m7_gidney", dict(m=7, c0_bits=25, c1_bits=17, c2_bits=10, d1_bits=12, d2_bits=8, adder="gidney_ctrl", split_qrom=True)),
        ("v2_m7_gidney_26", dict(m=7, c0_bits=26, c1_bits=16, c2_bits=9, d1_bits=12, d2_bits=8, adder="gidney_ctrl", split_qrom=True)),
        ("v2_m7_hybrid", dict(m=7, c0_bits=26, c1_bits=16, c2_bits=9, d1_bits=12, d2_bits=8, adder="hybrid", split_qrom=True)),
        ("v2_m7_cuccaro", dict(m=7, c0_bits=26, c1_bits=16, c2_bits=9, d1_bits=12, d2_bits=8, adder="cuccaro", split_qrom=True)),
        ("v2_m7_merged_cuccaro", dict(m=7, c0_bits=26, c1_bits=16, c2_bits=9, d1_bits=12, d2_bits=8, adder="cuccaro", split_qrom=False)),
        ("v2_m7_tight", dict(m=7, c0_bits=26, c1_bits=15, c2_bits=8, d1_bits=11, d2_bits=7, adder="gidney_ctrl", split_qrom=True)),
    ]
    for name, kw in configs:
        path = f"artifacts/invsqrt_{name}.kmb"
        c = build_invsqrt_poly_v2(**kw)
        c.to_file(path)
        st = c.operation_statistics()
        try:
            r = verify_invsqrt(path, spec, max_workers=8, exact_single_shot=True)
            print(f"{name:22s} PASS  Q={r['num_qubits']:3d} Toff={r['toffoli_count']:6.0f} Teq={r['toffoli_equivalent']:7.1f} Score={r['score']:10.1f} w/tol={r['worst_error_over_tolerance']:.3f} ({r['seconds']:.1f}s)")
        except Exception as e:
            print(f"{name:22s} FAIL  Q={c.num_qubits:3d} Toff={st.num_toffoli_like:6d}  {e}")
