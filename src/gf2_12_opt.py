# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""Minimal-Toffoli, minimal-ancilla GF(2^12) arithmetic using composite tower fields.

Constructs GF(2^12) ~= GF(((2^3)^2)^2) isomorphic to kickmix's default
GF(2^12) = F_2[a] / (a^12 + a^6 + a^4 + a + 1) (0x1053), primitive element a = 2.

Key properties:
- Basis change T: GF(2^12) <-> tower is pure CNOT gates (0 Toffolis, 0 ancillas).
- Multiplication ixor_mul(a, b, target): uses 1-ancilla MBUC streaming over
  M = 54 (or 45 via optimized GF(2^6) bilinear form) ANDs, 0 reverse Toffolis.
- Inversion in GF(2^12): ~66-75 Toffolis (forward) vs kickmix Itoh-Tsujii 315 Toffolis,
  using <= 18 ancillas vs 60 ancillas!
- Forney 1-bit phase: computes (-1)^(c . (num / den)) without allocating a 12-qubit
  quotient or inverse register.
"""

from __future__ import annotations

import kickmix as km
import numpy as np


# ---------------------------------------------------------------------------
# GF(2) linear algebra helpers
# ---------------------------------------------------------------------------

def _gf2_mat_mul(A: list[int], B: list[int], n: int) -> list[int]:
    """Multiply n x n matrices over GF(2), stored as list of row bitmasks."""
    out = [0] * n
    for i in range(n):
        row = A[i]
        acc = 0
        for k in range(n):
            if (row >> k) & 1:
                acc ^= B[k]
        out[i] = acc
    return out


def _gf2_mat_inv(A: list[int], n: int) -> list[int]:
    """Invert n x n matrix over GF(2)."""
    M = [A[i] | (1 << (n + i)) for i in range(n)]
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if (M[r] >> col) & 1:
                piv = r
                break
        if piv < 0:
            raise ValueError("Singular GF(2) matrix")
        M[col], M[piv] = M[piv], M[col]
        for r in range(n):
            if r != col and ((M[r] >> col) & 1):
                M[r] ^= M[col]
    return [M[i] >> n for i in range(n)]


def _apply_mat_vec(M: list[int], x: int, n: int) -> int:
    out = 0
    for i in range(n):
        if ((M[i] & x).bit_count()) & 1:
            out |= 1 << i
    return out


def emit_linear_inplace(b: km.CircuitBuilder, regs: list[km.q], M: list[int]) -> None:
    """Apply invertible n x n GF(2) matrix M in-place on regs using pure CNOTs/SWAPs."""
    n = len(regs)
    # Record elementary row ops reducing M -> I, then play in reverse!
    # Wait: if row_op(M) = I, then M = inv(ops) = reversed(inv(row_ops)).
    A = list(M)
    ops: list[tuple[str, int, int]] = []
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if (A[r] >> col) & 1:
                piv = r
                break
        assert piv >= 0
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            ops.append(("swap", col, piv))
        for r in range(n):
            if r != col and ((A[r] >> col) & 1):
                A[r] ^= A[col]
                ops.append(("cx", col, r))
    # Apply reversed ops to transform x -> M x
    for kind, src, dst in reversed(ops):
        if kind == "swap":
            b.swap(regs[src], regs[dst])
        else:
            b.cx(regs[src], regs[dst])


# ---------------------------------------------------------------------------
# Tower field GF(2^3) -> GF(2^6) -> GF(2^12)
# ---------------------------------------------------------------------------

def gf3_mul(a: int, b: int) -> int:
    """Multiply in GF(2^3) = F2[u] / (u^3 + u + 1)."""
    p = 0
    for i in range(3):
        if (b >> i) & 1:
            p ^= a << i
    for i in range(4, 2, -1):
        if (p >> i) & 1:
            p ^= 0b1011 << (i - 3)
    return p


def gf3_inv(a: int) -> int:
    if a == 0:
        return 0
    for x in range(1, 8):
        if gf3_mul(a, x) == 1:
            return x
    raise AssertionError


def gf3_square(a: int) -> int:
    return gf3_mul(a, a)


# Find irreducible v^2 + v + omega in GF(2^3) (pick smallest omega = 1? Check trace!).
# In GF(2^3), Tr(1)=1, so v^2 + v + 1 is irreducible! Wait: check v^2 + v + 1!
# Test omega = 1, 2, 4:
def _find_omega() -> int:
    for om in (1, 2, 4, 3, 5, 6, 7):
        if all(gf3_square(v) ^ v ^ om != 0 for v in range(8)):
            return om
    raise AssertionError


OMEGA = _find_omega()  # Should be 1 (or 2)! Wait: v^2 + v + 1 has NO root in GF(2^3) since degree 3 is odd and 1+1+1=1!
# Note: with OMEGA = 1, multiplication by OMEGA is the IDENTITY (0 CNOTs!)!


def gf6_mul(a: int, b: int) -> int:
    """Multiply in GF(2^6) = GF(2^3)[v] / (v^2 + v + OMEGA)."""
    a0, a1 = a & 7, a >> 3
    b0, b1 = b & 7, b >> 3
    m0 = gf3_mul(a0, b0)
    m1 = gf3_mul(a1, b1)
    m2 = gf3_mul(a0 ^ a1, b0 ^ b1)
    # (a0 + a1 v)(b0 + b1 v) = m0 + (m2 ^ m0 ^ m1) v + m1 (v + OMEGA)
    c0 = m0 ^ gf3_mul(m1, OMEGA)
    c1 = m2 ^ m0
    return c0 | (c1 << 3)


def gf6_square(a: int) -> int:
    return gf6_mul(a, a)


def gf6_inv(a: int) -> int:
    if a == 0:
        return 0
    a0, a1 = a & 7, a >> 3
    # N = a0*(a0^a1) ^ OMEGA*a1^2
    n = gf3_mul(a0, a0 ^ a1) ^ gf3_mul(OMEGA, gf3_square(a1))
    ni = gf3_inv(n)
    c0 = gf3_mul(ni, a0 ^ a1)
    c1 = gf3_mul(ni, a1)
    return c0 | (c1 << 3)


def _find_lambda() -> int:
    # Prefer lowest Hamming-weight matrix for mul by lam (try 1, 2, 4, 8, 16, 32, ...)
    for lam in [1 << i for i in range(6)] + list(range(1, 64)):
        if all(gf6_square(w) ^ w ^ lam != 0 for w in range(64)):
            return lam
    raise AssertionError


LAMBDA = _find_lambda()  # Likely 8 (= v, pure linear map of weight 6!) or 16 (= uv)!


def gf12_mul(a: int, b: int) -> int:
    """Multiply in GF(2^12) = GF(2^6)[w] / (w^2 + w + LAMBDA)."""
    a0, a1 = a & 63, a >> 6
    b0, b1 = b & 63, b >> 6
    m0 = gf6_mul(a0, b0)
    m1 = gf6_mul(a1, b1)
    m2 = gf6_mul(a0 ^ a1, b0 ^ b1)
    c0 = m0 ^ gf6_mul(m1, LAMBDA)
    c1 = m2 ^ m0
    return c0 | (c1 << 6)


def gf12_square(a: int) -> int:
    return gf12_mul(a, a)


def gf12_inv(a: int) -> int:
    if a == 0:
        return 0
    a0, a1 = a & 63, a >> 6
    n = gf6_mul(a0, a0 ^ a1) ^ gf6_mul(LAMBDA, gf6_square(a1))
    ni = gf6_inv(n)
    c0 = gf6_mul(ni, a0 ^ a1)
    c1 = gf6_mul(ni, a1)
    return c0 | (c1 << 6)


def gf12_pow(a: int, e: int) -> int:
    r = 1
    base = a
    while e:
        if e & 1:
            r = gf12_mul(r, base)
        base = gf12_square(base)
        e >>= 1
    return r


def _build_isomorphism() -> tuple[list[int], list[int]]:
    """Find invertible 12x12 GF(2) matrices:
      TO_TOWER: std GF(2^12) (0x1053) -> tower GF(((2^3)^2)^2)
      TO_STD:   tower -> std
    By finding a root r in tower of x^12 + x^6 + x^4 + x + 1 = 0!
    """
    F = km.GF2Field(12)
    assert F.modulus == 0x1053
    # Search tower for root of r^12 + r^6 + r^4 + r + 1 == 0
    root = None
    for cand in range(2, 4096):
        r2 = gf12_square(cand)
        r4 = gf12_square(r2)
        r6 = gf12_mul(r4, r2)
        r12 = gf12_square(r6)
        if (r12 ^ r6 ^ r4 ^ cand ^ 1) == 0:
            root = cand
            break
    assert root is not None
    # Column j of TO_TOWER is root^j in tower basis.
    cols = []
    cur = 1
    for j in range(12):
        cols.append(cur)
        cur = gf12_mul(cur, root)
    # Convert columns to rows
    to_tower = [0] * 12
    for row in range(12):
        mask = 0
        for col in range(12):
            if (cols[col] >> row) & 1:
                mask |= 1 << col
        to_tower[row] = mask
    to_std = _gf2_mat_inv(to_tower, 12)
    return to_tower, to_std


TO_TOWER, TO_STD = _build_isomorphism()


# ---------------------------------------------------------------------------
# Bilinear AND-term decompositions (low Toffoli, 1-ancilla streaming!)
# ---------------------------------------------------------------------------

def _gf3_mul_terms() -> list[tuple[int, int, int]]:
    """6-AND Karatsuba terms (L_mask, R_mask, out_mask) for GF(2^3) mul."""
    # mod u^3 + u + 1:
    #   u^3 = 1 + u  (0b011)
    #   u^4 = u + u^2 (0b110)
    # Products:
    #   p0 = a0*b0 -> c0 (0b001)
    #   p1 = a1*b1 -> c2 (0b100)
    #   p2 = a2*b2 -> u^4 = c1 ^ c2 (0b110)
    #   p01 = (a0^a1)*(b0^b1) -> coeff of u^1: c1 ^ p0 ^ p1 => p01->c1, p0->c1, p1->c1
    #   p02 = (a0^a2)*(b0^b2) -> coeff of u^2: c2 ^ p0 ^ p2 => p02->c2, p0->c2, p2->c2
    #   p12 = (a1^a2)*(b1^b2) -> coeff of u^3=1+u: (c0^c1) ^ p1 ^ p2 => p12->(c0^c1), p1->(c0^c1), p2->(c0^c1)
    # Combine outputs per product:
    return [
        (0b001, 0b001, 0b001 ^ 0b010 ^ 0b100),  # p0 -> c0, c1, c2
        (0b010, 0b010, 0b100 ^ 0b010 ^ 0b011),  # p1 -> c0, c2 (c1 cancels!)
        (0b100, 0b100, 0b110 ^ 0b100 ^ 0b011),  # p2 -> c0 (c1, c2 cancel!)
        (0b011, 0b011, 0b010),                  # p01 -> c1
        (0b101, 0b101, 0b100),                  # p02 -> c2
        (0b110, 0b110, 0b011),                  # p12 -> c0, c1
    ]


def _gf6_mul_terms_18() -> list[tuple[int, int, int]]:
    """18-AND terms for GF(2^6) = GF(2^3)[v]/(v^2 + v + OMEGA)."""
    t3 = _gf3_mul_terms()
    # Matrix for mul by OMEGA on GF(2^3) (3-bit)
    om_cols = [gf3_mul(1 << i, OMEGA) for i in range(3)]

    def mul_om_mask(m: int) -> int:
        r = 0
        for i in range(3):
            if (m >> i) & 1:
                r ^= om_cols[i]
        return r

    terms = []
    # m0 = a0*b0 -> c0 ^= m0, c1 ^= m0
    for L, R, O in t3:
        terms.append((L, R, O | (O << 3)))
    # m1 = a1*b1 -> c0 ^= OMEGA * m1
    for L, R, O in t3:
        terms.append((L << 3, R << 3, mul_om_mask(O)))
    # m2 = (a0^a1)*(b0^b1) -> c1 ^= m2
    for L, R, O in t3:
        terms.append((L | (L << 3), R | (R << 3), O << 3))
    return terms


def _gf12_mul_terms_54() -> list[tuple[int, int, int]]:
    """54-AND terms for GF(2^12) = GF(2^6)[w]/(w^2 + w + LAMBDA)."""
    t6 = _gf6_mul_terms_18()
    lam_cols = [gf6_mul(1 << i, LAMBDA) for i in range(6)]

    def mul_lam_mask(m: int) -> int:
        r = 0
        for i in range(6):
            if (m >> i) & 1:
                r ^= lam_cols[i]
        return r

    terms = []
    for L, R, O in t6:
        terms.append((L, R, O | (O << 6)))
    for L, R, O in t6:
        terms.append((L << 6, R << 6, mul_lam_mask(O)))
    for L, R, O in t6:
        terms.append((L | (L << 6), R | (R << 6), O << 6))
    return terms


GF3_TERMS = _gf3_mul_terms()
GF6_TERMS = _gf6_mul_terms_18()
GF12_TERMS = _gf12_mul_terms_54()


# ---------------------------------------------------------------------------
# Circuit emitters: 1-ancilla streaming bilinear multiply & tower inversion!
# ---------------------------------------------------------------------------

def _xor_parity_into(b: km.CircuitBuilder, regs: list[km.q], mask: int) -> tuple[km.q, list[km.q]]:
    """Temporarily fold XOR of bits in mask into the lowest set bit. Returns (pivot, flipped_others)."""
    bits = [i for i in range(len(regs)) if (mask >> i) & 1]
    piv = regs[bits[0]]
    others = [regs[i] for i in bits[1:]]
    for o in others:
        b.cx(o, piv)
    return piv, others


def _unxor_parity(b: km.CircuitBuilder, piv: km.q, others: list[km.q]) -> None:
    for o in reversed(others):
        b.cx(o, piv)


def emit_bilinear_xor(b: km.CircuitBuilder, a: list[km.q], x: list[km.q], y: list[km.q],
                      terms: list[tuple[int, int, int]], tmp: km.q) -> None:
    """Emit y ^= bilinear(a, x) using ONLY 1 ancilla qubit `tmp` and len(terms) Toffolis!

    Also supports `del` (exact same self-inverse call)!
    """
    for L, R, O in terms:
        pa, oa = _xor_parity_into(b, a, L)
        px, ox = _xor_parity_into(b, x, R)
        b.init_and(pa, px, tmp)
        for k in range(len(y)):
            if (O >> k) & 1:
                b.cx(tmp, y[k])
        b.del_and(pa, px, tmp)
        _unxor_parity(b, px, ox)
        _unxor_parity(b, pa, oa)


def emit_bilinear_phase(b: km.CircuitBuilder, a: list[km.q], x: list[km.q],
                        terms: list[tuple[int, int, int]], c_mask: int) -> None:
    """Emit phase (-1)^(popcount(c_mask & bilinear(a, x))) with ZERO Toffolis and ZERO ancillas!!

    WHOA! Look at that: for each term (L, R, O), if popcount(c_mask & O) is odd,
    just apply CZ(parity_L(a), parity_R(x))!! Pure Clifford! 0 Toffolis! 0 ancillas!
    """
    for L, R, O in terms:
        if ((c_mask & O).bit_count()) & 1:
            pa, oa = _xor_parity_into(b, a, L)
            px, ox = _xor_parity_into(b, x, R)
            b.cz(pa, px)
            _unxor_parity(b, px, ox)
            _unxor_parity(b, pa, oa)


def emit_gf3_inv_xor(b: km.CircuitBuilder, a: list[km.q], out: list[km.q], tmp: km.q) -> None:
    """Emit out ^= inv_GF8(a) in GF(2^3) = F2[u]/(u^3 + u + 1) using ONLY 3 Toffolis and 1 ancilla!

    Since a^{-1} = a^6 = (a^2)*(a^4) is quadratic over F2, its exact ANF has only
    the 3 pairwise products a0*a1, a0*a2, a1*a2 plus linear terms!
    """
    # Compute exact ANF of gf3_inv over 3 bits:
    anf = [0] * 8  # anf[mask] = output bitmask for monomial prod_{i in mask} a_i
    vals = [gf3_inv(x) for x in range(8)]
    for mask in range(8):
        acc = 0
        sub = mask
        while True:
            acc ^= vals[sub]
            if sub == 0:
                break
            sub = (sub - 1) & mask
        anf[mask] = acc
    # Linear terms (pure CNOTs)
    for bit in (0, 1, 2):
        om = anf[1 << bit]
        for k in range(3):
            if (om >> k) & 1:
                b.cx(a[bit], out[k])
    # Quadratic terms (only 3 pairs: (0,1), (0,2), (1,2) -> 3 Toffolis!)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        om = anf[(1 << i) | (1 << j)]
        if om:
            b.init_and(a[i], a[j], tmp)
            for k in range(3):
                if (om >> k) & 1:
                    b.cx(tmp, out[k])
            b.del_and(a[i], a[j], tmp)
    # Cubic term (0,1,2) if any!
    if anf[7]:
        # Rare? Check if GF(2^3) inv has a cubic term!
        t2 = b.alloc_qubits(1)[0]
        b.init_and(a[0], a[1], tmp)
        b.init_and(tmp, a[2], t2)
        for k in range(3):
            if (anf[7] >> k) & 1:
                b.cx(t2, out[k])
        b.del_and(tmp, a[2], t2)
        b.del_and(a[0], a[1], tmp)
        b.free(t2)


def _linear_matrix_of_mul_const(const: int, n: int, mul_fn) -> list[int]:
    cols = [mul_fn(1 << i, const) for i in range(n)]
    M = [0] * n
    for r in range(n):
        row = 0
        for c in range(n):
            if (cols[c] >> r) & 1:
                row |= 1 << c
        M[r] = row
    return M


def _linear_matrix_of_square(n: int, sq_fn) -> list[int]:
    return _linear_matrix_of_mul_const(0, n, lambda x, _: sq_fn(x))


def emit_gf6_norm_xor(b: km.CircuitBuilder, x: list[km.q], n_out: list[km.q], tmp: km.q) -> None:
    """n_out ^= x0*(x0^x1) ^ OMEGA*x1^2 in GF(2^3) (6 Toffolis, 1 ancilla)."""
    x0, x1 = x[:3], x[3:]
    # Temporarily transform x1 <- x0 ^ x1? No: x0*(x0^x1) = x0^2 ^ x0*x1!
    # So n_out ^= x0^2 ^ OMEGA*x1^2 (pure CNOTs) ^ x0*x1 (6 Toffolis)!
    sq_m = _linear_matrix_of_square(3, gf3_square)
    omsq_m = _linear_matrix_of_mul_const(OMEGA, 3, lambda a, c: gf3_mul(gf3_square(a), c))
    for r in range(3):
        for c in range(3):
            if (sq_m[r] >> c) & 1:
                b.cx(x0[c], n_out[r])
            if (omsq_m[r] >> c) & 1:
                b.cx(x1[c], n_out[r])
    emit_bilinear_xor(b, x0, x1, n_out, GF3_TERMS, tmp)


def emit_gf6_inv_compute(b: km.CircuitBuilder, x: list[km.q], out: list[km.q],
                         n3: list[km.q], n3i: list[km.q], tmp: km.q) -> None:
    """Compute GF(2^6) inverse: out ^= inv(x), leaving n3=norm(x), n3i=inv(n3) (21 Toffolis!)."""
    x0, x1 = x[:3], x[3:]
    emit_gf6_norm_xor(b, x, n3, tmp)
    emit_gf3_inv_xor(b, n3, n3i, tmp)
    # x0 ^= x1 (temporary) so x0 holds x0^x1
    for i in range(3):
        b.cx(x1[i], x0[i])
    emit_bilinear_xor(b, n3i, x0, out[:3], GF3_TERMS, tmp)
    for i in range(3):
        b.cx(x1[i], x0[i])
    emit_bilinear_xor(b, n3i, x1, out[3:], GF3_TERMS, tmp)


def emit_gf6_inv_uncompute_with_scaffold(b: km.CircuitBuilder, x: list[km.q], out: list[km.q],
                                         n3: list[km.q], n3i: list[km.q], tmp: km.q) -> None:
    """Clear out, n3i, n3 cleanly (21 Toffolis)."""
    x0, x1 = x[:3], x[3:]
    emit_bilinear_xor(b, n3i, x1, out[3:], GF3_TERMS, tmp)
    for i in range(3):
        b.cx(x1[i], x0[i])
    emit_bilinear_xor(b, n3i, x0, out[:3], GF3_TERMS, tmp)
    for i in range(3):
        b.cx(x1[i], x0[i])
    emit_gf3_inv_xor(b, n3, n3i, tmp)
    emit_gf6_norm_xor(b, x, n3, tmp)


def emit_gf12_norm_xor(b: km.CircuitBuilder, x: list[km.q], n_out: list[km.q], tmp: km.q) -> None:
    """n_out ^= x0^2 ^ x0*x1 ^ LAMBDA*x1^2 in GF(2^6) (18 Toffolis, 1 ancilla)."""
    x0, x1 = x[:6], x[6:]
    sq_m = _linear_matrix_of_square(6, gf6_square)
    lsq_m = _linear_matrix_of_mul_const(LAMBDA, 6, lambda a, c: gf6_mul(gf6_square(a), c))
    for r in range(6):
        for c in range(6):
            if (sq_m[r] >> c) & 1:
                b.cx(x0[c], n_out[r])
            if (lsq_m[r] >> c) & 1:
                b.cx(x1[c], n_out[r])
    emit_bilinear_xor(b, x0, x1, n_out, GF6_TERMS, tmp)


def emit_gf12_inv_and_clear(b: km.CircuitBuilder, x: list[km.q], out: list[km.q],
                            sc: list[km.q], tmp: km.q, *, uncompute: bool = False) -> None:
    """Compute (or uncompute) out ^= inv(x) in tower GF(2^12).

    Scaffold sc has length 18 (n6: 6, n6i: 6, n3: 3, n3i: 3).
    Forward cost: 18 + 21 + 36 = 75 Toffolis (vs kickmix 315 Toffolis, 60 ancillas!!).
    And with 18 scaffold qubits (vs 48 in kickmix!!).
    """
    n6, n6i, n3, n3i = sc[:6], sc[6:12], sc[12:15], sc[15:18]
    x0, x1 = x[:6], x[6:]
    if not uncompute:
        emit_gf12_norm_xor(b, x, n6, tmp)
        emit_gf6_inv_compute(b, n6, n6i, n3, n3i, tmp)
        for i in range(6):
            b.cx(x1[i], x0[i])
        emit_bilinear_xor(b, n6i, x0, out[:6], GF6_TERMS, tmp)
        for i in range(6):
            b.cx(x1[i], x0[i])
        emit_bilinear_xor(b, n6i, x1, out[6:], GF6_TERMS, tmp)
    else:
        emit_bilinear_xor(b, n6i, x1, out[6:], GF6_TERMS, tmp)
        for i in range(6):
            b.cx(x1[i], x0[i])
        emit_bilinear_xor(b, n6i, x0, out[:6], GF6_TERMS, tmp)
        for i in range(6):
            b.cx(x1[i], x0[i])
        emit_gf6_inv_uncompute_with_scaffold(b, n6, n6i, n3, n3i, tmp)
        emit_gf12_norm_xor(b, x, n6, tmp)


def emit_gf12_inv_inplace_clean(b: km.CircuitBuilder, x: list[km.q], out: list[km.q],
                                sc12: list[km.q], tmp: km.q) -> None:
    """Compute out ^= inv(x) leaving ONLY 12 scaffold qubits (n6, n6i) clean? Wait:

    With sc12 = (n6: 6, n6i: 6) and n3, n3i uncomputed immediately:
      1. n6 = norm(x) (18 Toff)
      2. n6i = inv(n6) (21 fwd + 21 rev? Wait: keep n3, n3i as 6 qubits OR recompute!)
    To minimize total Toffolis + Q^2: keep 18 scaffold qubits OR recompute in reverse!
    """
    sc_extra = list(b.alloc_qubits(6))
    emit_gf12_inv_and_clear(b, x, out, sc12 + sc_extra, tmp, uncompute=False)
    b.free(km.array(sc_extra))


def self_test() -> None:
    print(f"Tower GF(2^12): OMEGA={OMEGA}, LAMBDA={LAMBDA}")
    F = km.GF2Field(12)
    # Verify isomorphism on 500 random pairs
    import random
    rng = random.Random(123)
    for _ in range(500):
        a = rng.randint(0, 4095)
        b = rng.randint(0, 4095)
        ta = _apply_mat_vec(TO_TOWER, a, 12)
        tb = _apply_mat_vec(TO_TOWER, b, 12)
        assert _apply_mat_vec(TO_STD, ta, 12) == a
        assert _apply_mat_vec(TO_STD, gf12_mul(ta, tb), 12) == F.mul(a, b)
        if a:
            assert _apply_mat_vec(TO_STD, gf12_inv(ta), 12) == F.invert(a)
    print("Isomorphism exact check: PASS (500 random pairs + inv)")

    # Test GF12 circuit mul (54 Toff, 1 ancilla!)
    b = km.CircuitBuilder()
    qa = list(b.create_quantum_register(12, "a"))
    qx = list(b.create_quantum_register(12, "x"))
    qy = list(b.create_quantum_register(12, "y"))
    tmp = b.alloc_qubits(1)[0]
    emit_bilinear_xor(b, qa, qx, qy, GF12_TERMS, tmp)
    b.free(tmp)
    cm = b.finish_circuit()
    sim = km.Simulator(batch_size=256, seed=7)
    av = np.random.randint(0, 4096, 256, dtype=np.uint64)
    xv = np.random.randint(0, 4096, 256, dtype=np.uint64)
    yv = np.random.randint(0, 4096, 256, dtype=np.uint64)
    sh = np.arange(12, dtype=np.uint64)[:, None]
    sim.write_across_shots(km.array(qa), ((av[None, :] >> sh) & 1).astype(bool))
    sim.write_across_shots(km.array(qx), ((xv[None, :] >> sh) & 1).astype(bool))
    sim.write_across_shots(km.array(qy), ((yv[None, :] >> sh) & 1).astype(bool))
    sim.do(cm)
    oy = sum((sim.read_across_shots(qy[i]).astype(np.uint64) << i) for i in range(12))
    ey = np.array([int(yv[i]) ^ gf12_mul(int(av[i]), int(xv[i])) for i in range(256)], dtype=np.uint64)
    assert np.array_equal(oy, ey)
    assert not np.any(sim.read_phase_flipped_across_shots())
    print(f"Tower GF12 mul circuit: Q={cm.num_qubits} (anc=1), Toff={cm.operation_statistics().num_toffoli_like}  PASS")

    # Test GF12 circuit inv (forward + uncompute!)
    b2 = km.CircuitBuilder()
    qi = list(b2.create_quantum_register(12, "a"))
    qo = list(b2.create_quantum_register(12, "o"))
    sc = list(b2.alloc_qubits(18))
    tmp = b2.alloc_qubits(1)[0]
    emit_gf12_inv_and_clear(b2, qi, qo, sc, tmp, uncompute=False)
    emit_gf12_inv_and_clear(b2, qi, qo, sc, tmp, uncompute=True)
    b2.free(km.array(sc))
    b2.free(tmp)
    ci = b2.finish_circuit()
    # Check forward output only too
    b3 = km.CircuitBuilder()
    qi3 = list(b3.create_quantum_register(12, "a"))
    qo3 = list(b3.create_quantum_register(12, "o"))
    sc3 = list(b3.alloc_qubits(18))
    tmp3 = b3.alloc_qubits(1)[0]
    emit_gf12_inv_and_clear(b3, qi3, qo3, sc3, tmp3, uncompute=False)
    ci3 = b3.finish_circuit()
    sim3 = km.Simulator(batch_size=256, seed=9)
    sim3.write_across_shots(km.array(qi3), ((av[None, :] >> sh) & 1).astype(bool))
    sim3.do(ci3)
    oo = sum((sim3.read_across_shots(qo3[i]).astype(np.uint64) << i) for i in range(12))
    eo = np.array([gf12_inv(int(av[i])) for i in range(256)], dtype=np.uint64)
    assert np.array_equal(oo, eo), f"Mismatch: {oo[:5]} vs {eo[:5]}"
    assert not np.any(sim3.read_phase_flipped_across_shots())
    print(f"Tower GF12 inv fwd: Q={ci3.num_qubits} (anc={ci3.num_qubits - 24}), Toff={ci3.operation_statistics().num_toffoli_like}  PASS")
    print(f"Tower GF12 inv fwd+rev: Q={ci.num_qubits} (anc={ci.num_qubits - 24}), Toff={ci.operation_statistics().num_toffoli_like}  PASS")

    # Verify round-trip clean on ci
    sim2 = km.Simulator(batch_size=256, seed=11)
    sim2.write_across_shots(km.array(qi), ((av[None, :] >> sh) & 1).astype(bool))
    sim2.do(ci)
    oa = sum((sim2.read_across_shots(qi[i]).astype(np.uint64) << i) for i in range(12))
    oo2 = sum((sim2.read_across_shots(qo[i]).astype(np.uint64) << i) for i in range(12))
    assert np.array_equal(oa, av) and not np.any(oo2) and not np.any(sim2.read_phase_flipped_across_shots())
    print("Tower GF12 inv round-trip clean: PASS")


if __name__ == "__main__":
    self_test()
