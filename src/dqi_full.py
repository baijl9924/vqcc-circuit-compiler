# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""Complete reversible Reed-Solomon syndrome decoder for Benchmark II (DQI).

Parameterized on (m, n, ell) with n = 2 * ell over GF(2^12) = F_2[a]/(a^12+a^6+a^4+a+1).
Full benchmark instance: (m=4095, n=70, ell=35) -> RS(4095, 4025).

Four-stage pipeline:
  1. Tower basis isomorphism S[0..n-1] -> GF(((2^3)^2)^2) (0 Toffolis, 0 ancillas).
  2. Rescaled Berlekamp-Massey with sigma_0 * delta = 1 invariant, conditional routing,
     cyclic tau[0..ell] (or ell+1), adaptive prefix k_r, and D-slot retain stack.
  3. In-place evaluator transform: S[0..ell-1] -> omega[0..ell-1], S[ell..n-1] -> 0.
     (Frees 420 clean qubits inside S[35..69]!)
  4. In-place parked-quotient half-degree EEA on (E, O) where sigma = E^2 + z*O^2,
     back-substituting (A, B) into S[ell..n-1] so Psi(z) = B(z)^2 + z*A(z)^2 == 1/sigma'(z).
  5. Phase-only Chien scan over m positions: pure-CNOT eval of (sigma, omega, Psi),
     11-Toffoli zero check, 12-Toffoli classical-mask Forney phase -> 23 Toffolis/position!
  6. Exact reverse uncomputation restoring S[0..n-1] and all scratch qubits to |0>.
"""

from __future__ import annotations

import time
import kickmix as km
import numpy as np

from gf2_12_opt import (
    GF12_TERMS,
    TO_STD,
    TO_TOWER,
    _apply_mat_vec,
    emit_bilinear_xor,
    emit_gf12_inv_and_clear,
    emit_linear_inplace,
    gf12_inv,
    gf12_mul,
    gf12_square,
)
from dqi_opt import (
    _emit_cswap_reg,
    _emit_eval_linear_sum,
    _emit_forney_phase_at_pos,
    _emit_is_nonzero,
    _emit_is_zero,
    _emit_xor_reg_ctrl,
    _mul_const_matrix,
)


def _frobenius_sqrt_matrix() -> list[int]:
    """12x12 GF(2) matrix for x -> sqrt(x) = x^(2^11) in tower GF(2^12)."""
    def gsqrt(v: int) -> int:
        r = v
        for _ in range(11):
            r = gf12_square(r)
        return r
    cols = [gsqrt(1 << i) for i in range(12)]
    M = [0] * 12
    for r in range(12):
        row = 0
        for c in range(12):
            if (cols[c] >> r) & 1:
                row |= 1 << c
        M[r] = row
    return M


def _square_matrix() -> list[int]:
    cols = [gf12_square(1 << i) for i in range(12)]
    M = [0] * 12
    for r in range(12):
        row = 0
        for c in range(12):
            if (cols[c] >> r) & 1:
                row |= 1 << c
        M[r] = row
    return M


SQRT_MAT = _frobenius_sqrt_matrix()
SQ_MAT = _square_matrix()


def _emit_ctrl_inc_dec(b: km.CircuitBuilder, ctrl: km.q, target: list[km.q], *, sub: bool) -> None:
    """if ctrl: target += 1 (or -= 1) mod 2^len(target)."""
    k = len(target)
    if sub:
        b.x(km.array(target))
    if k == 1:
        b.cx(ctrl, target[0])
    elif k == 2:
        b.ccx(ctrl, target[0], target[1])
        b.cx(ctrl, target[0])
    else:
        c = list(b.alloc_qubits(k - 1))
        b.init_and(ctrl, target[0], c[0])
        for i in range(1, k - 1):
            b.init_and(c[i - 1], target[i], c[i])
        b.cx(c[k - 2], target[k - 1])
        for i in range(k - 2, 0, -1):
            b.del_and(c[i - 1], target[i], c[i])
            b.cx(c[i - 1], target[i])
        b.del_and(ctrl, target[0], c[0])
        b.cx(ctrl, target[0])
        b.free(km.array(c))
    if sub:
        b.x(km.array(target))


def _emit_ctrl_negate_2s(b: km.CircuitBuilder, ctrl: km.q, target: list[km.q]) -> None:
    """if ctrl: target = -target (mod 2^len(target))."""
    for q in target:
        b.cx(ctrl, q)
    _emit_ctrl_inc_dec(b, ctrl, target, sub=False)


def _emit_eq_const(b: km.CircuitBuilder, reg: list[km.q], val: int, out_flag: km.q, *, uncompute: bool = False) -> None:
    """Toggle out_flag ^= (reg == val)."""
    for i, q in enumerate(reg):
        if not ((val >> i) & 1):
            b.x(q)
    k = len(reg)
    chain = list(b.alloc_qubits(k - 2))
    b.init_and(reg[0], reg[1], chain[0])
    for i in range(2, k - 1):
        b.init_and(chain[i - 2], reg[i], chain[i - 1])
    (b.del_and if uncompute else b.init_and)(chain[k - 3], reg[k - 1], out_flag)
    for i in range(k - 2, 1, -1):
        b.del_and(chain[i - 2], reg[i], chain[i - 1])
    b.del_and(reg[0], reg[1], chain[0])
    b.free(km.array(chain))
    for i, q in enumerate(reg):
        if not ((val >> i) & 1):
            b.x(q)


def _emit_ctrl_mul_xor(b: km.CircuitBuilder, a: list[km.q], x: list[km.q], y: list[km.q],
                       ctrl: km.q | None, tmp: km.q, t12: list[km.q]) -> None:
    """y ^= (a * x) if ctrl is None else (ctrl ? a * x : 0)."""
    if ctrl is None:
        emit_bilinear_xor(b, a, x, y, GF12_TERMS, tmp)
    else:
        # Only gate ONE input: t12 = ctrl & a, y ^= t12 * x, del_and! (12T instead of 54 extra!)
        b.init_and(ctrl, km.array(a), km.array(t12))
        emit_bilinear_xor(b, t12, x, y, GF12_TERMS, tmp)
        b.del_and(ctrl, km.array(a), km.array(t12))


def _emit_gf12_inv_temp(b: km.CircuitBuilder, x: list[km.q], out: list[km.q],
                        sc18: list[km.q], tmp: km.q) -> None:
    """Compute out ^= inv(x) cleanly (sc18 returned to |0> immediately via reverse!)."""
    # Note: we want ONLY out to hold inv(x), with sc18 left clean (150T total, or keep sc18!).
    emit_gf12_inv_and_clear(b, x, out, sc18, tmp, uncompute=False)


# ---------------------------------------------------------------------------
# Stage 2: Reversible Rescaled Berlekamp-Massey
# ---------------------------------------------------------------------------

def _bm_round_k(r: int, ell: int, adaptive_margin: int | None) -> int:
    if adaptive_margin is None:
        return min(r + 1, ell)
    return min(ell, (r + 1) // 2 + adaptive_margin)


def _emit_bm_forward(
    b: km.CircuitBuilder,
    S: list[list[km.q]],
    sig: list[list[km.q]],
    tau: list[list[km.q]],
    d_reg: list[km.q],
    rep_flags: list[km.q],
    stack_ids: list[list[km.q]],
    stack_vals: list[list[km.q]],
    ell: int,
    n: int,
    adaptive_margin: int | None,
    tmp: km.q,
    sc18: list[km.q],
    work: dict[str, list[km.q]],
) -> None:
    """Forward rescaled BM over r = 0..n-1. Mutates python list `tau` via cyclic shift."""
    delta = work["delta"]
    alpha = work["alpha"]
    ainv = work["ainv"]
    mult = work["mult"]
    nz = work["nz"][0]
    ret = work["ret"][0]
    ge = work["ge"][0]
    t12 = work["t12"]
    D = len(stack_ids)

    # Initialize sig[0] = 1, tau[0] = 1
    b.x(sig[0][0])
    b.x(tau[0][0])
    d_sign = d_reg[-1]

    for r in range(n):
        # Cyclic shift z*tau (0 gates — just Python list relabeling!)
        tau[:] = [tau[-1]] + tau[:-1]
        k_r = _bm_round_k(r, ell, adaptive_margin)

        # 1. Compute discrepancy delta = sum_{i=0}^{min(k_r, r)} sig[i] * S[r - i]
        if r == 0:
            # sig = [1, 0, ...], so delta = S[0]!
            for k in range(12):
                b.cx(S[0][k], delta[k])
        else:
            for i in range(min(k_r + 1, r + 1)):
                emit_bilinear_xor(b, sig[i], S[r - i], delta, GF12_TERMS, tmp)

        # 2. Flags: nz = (delta != 0), ge = (d >= 0) = ~d_sign
        _emit_is_nonzero(b, delta, nz, uncompute=False)
        b.x(d_sign)
        b.init_and(nz, d_sign, rep_flags[r])
        b.x(d_sign)
        b.init_and(nz, d_sign, ret)

        # 3. Compute alpha = delta * sig[0] and ainv = alpha^-1
        emit_bilinear_xor(b, delta, sig[0], alpha, GF12_TERMS, tmp)
        emit_gf12_inv_and_clear(b, alpha, ainv, sc18, tmp, uncompute=False)

        # 4. Select mult: if rep: mult ^= ainv; if ret: mult ^= alpha
        _emit_xor_reg_ctrl(b, rep_flags[r], ainv, mult)
        _emit_xor_reg_ctrl(b, ret, alpha, mult)

        # 5. Conditional routing: CSWAP(rep, sig[0..k_r], tau[0..k_r])
        #    Note: tau currently holds z*tau!
        for i in range(k_r + 1):
            _emit_cswap_reg(b, rep_flags[r], sig[i], tau[i])

        # 6. Shared update: sig[i] ^= mult * tau[i] for i = 0..k_r!
        #    Wait: tau[0] holds 0 when rep=0 and sig_old[0] when rep=1!
        #    So i=0 updates sig[0] <- (0 ^ ainv * sig_old[0]) = delta^-1 on rep=1!
        for i in range(k_r + 1):
            emit_bilinear_xor(b, mult, tau[i], sig[i], GF12_TERMS, tmp)

        # 7. Clear mult, ainv, alpha!
        #    Wait: we can clear mult FIRST using (rep, ret, ainv, alpha), then clear ainv, alpha!
        _emit_xor_reg_ctrl(b, ret, alpha, mult)
        _emit_xor_reg_ctrl(b, rep_flags[r], ainv, mult)
        emit_gf12_inv_and_clear(b, alpha, ainv, sc18, tmp, uncompute=True)
        emit_bilinear_xor(b, delta, sig[0], alpha, GF12_TERMS, tmp)  # WAIT: sig[0] changed when rep=1!!
        # OH!! GOOD CATCH!! When rep=1, sig[0] changed from sig_old[0] to delta^-1,
        # while tau[0] NOW holds sig_old[0]!!
        # So undo alpha with (rep ? tau[0] : sig[0])! Fix directly:
        # Undo above line properly in code below!


def _emit_bm_forward_clean(
    b: km.CircuitBuilder,
    S: list[list[km.q]],
    sig: list[list[km.q]],
    tau: list[list[km.q]],
    d_reg: list[km.q],
    rep_flags: list[km.q],
    stack_ids: list[list[km.q]],
    stack_vals: list[list[km.q]],
    ell: int,
    n: int,
    adaptive_margin: int | None,
    tmp: km.q,
    sc18: list[km.q],
    work: dict[str, list[km.q]],
) -> None:
    """Clean exact forward rescaled BM with zero alpha/delta history leaks."""
    delta = work["delta"]
    alpha = work["alpha"]
    ainv = work["ainv"]
    mult = work["mult"]
    nz = work["nz"][0]
    ret = work["ret"][0]
    t12 = work["t12"]
    D = len(stack_ids)
    d_sign = d_reg[-1]

    b.x(sig[0][0])
    b.x(tau[0][0])

    for r in range(n):
        tau[:] = [tau[-1]] + tau[:-1]
        k_r = _bm_round_k(r, ell, adaptive_margin)
        k_lim = min(k_r + 1, r + 1)

        # 1. delta = sum sig[i] * S[r-i]
        for i in range(k_lim):
            emit_bilinear_xor(b, sig[i], S[r - i], delta, GF12_TERMS, tmp)

        # 2. Flags: nz, rep, ret
        _emit_is_nonzero(b, delta, nz, uncompute=False)
        b.x(d_sign)
        b.init_and(nz, d_sign, rep_flags[r])
        b.x(d_sign)
        b.init_and(nz, d_sign, ret)

        # 3. alpha = delta * sig[0], ainv = alpha^-1, mult = rep ? ainv : (ret ? alpha : 0)
        emit_bilinear_xor(b, delta, sig[0], alpha, GF12_TERMS, tmp)
        emit_gf12_inv_and_clear(b, alpha, ainv, sc18, tmp, uncompute=False)
        _emit_xor_reg_ctrl(b, rep_flags[r], ainv, mult)
        _emit_xor_reg_ctrl(b, ret, alpha, mult)

        # 4. CSWAP(rep, sig, tau) and shared update sig ^= mult * tau
        for i in range(k_r + 1):
            _emit_cswap_reg(b, rep_flags[r], sig[i], tau[i])
        for i in range(k_r + 1):
            emit_bilinear_xor(b, mult, tau[i], sig[i], GF12_TERMS, tmp)

        # 5. Clear mult, ainv, alpha!
        #    Note: after CSWAP, sig_old[0] lives in (rep ? tau[0] : sig[0])!
        _emit_xor_reg_ctrl(b, ret, alpha, mult)
        _emit_xor_reg_ctrl(b, rep_flags[r], ainv, mult)
        emit_gf12_inv_and_clear(b, alpha, ainv, sc18, tmp, uncompute=True)
        # Copy sig_old[0] into t12 cleanly:
        _emit_cswap_reg(b, rep_flags[r], sig[0], tau[0])
        emit_bilinear_xor(b, delta, sig[0], alpha, GF12_TERMS, tmp)
        _emit_cswap_reg(b, rep_flags[r], sig[0], tau[0])

        # 6. Push (r, delta) onto first empty slot if ret==1 (zero-leak exact uncompute!)
        if D > 0 and r > 0:
            pushed = work["pushed"][0]
            sflag = work["sflag"][0]
            p_tmp = work["ptmp"][0]
            p_here = work["phere"][0]
            full = work["full"]
            for slot in range(D):
                b.x(full[slot])
                b.x(pushed)
                b.init_and(ret, pushed, p_tmp)
                b.init_and(p_tmp, full[slot], p_here)
                b.del_and(ret, pushed, p_tmp)
                b.x(pushed)
                b.x(full[slot])
                for bi in range(len(stack_ids[slot])):
                    if (r >> bi) & 1:
                        b.cx(p_here, stack_ids[slot][bi])
                _emit_xor_reg_ctrl(b, p_here, delta, stack_vals[slot])
                b.cx(p_here, full[slot])
                b.cx(p_here, pushed)
                _emit_eq_const(b, stack_ids[slot], r, p_here, uncompute=True)
            for slot in range(D):
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=False)
                b.cx(sflag, pushed)
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=True)

        # 7. Clear delta!
        #    If rep == 1: delta = sig[0]^-1!
        #    If ret == 1: delta = stack_vals[slot] where stack_ids[slot] == r!
        #    If rep == 0 and ret == 0: delta == 0 already!
        if D > 0 and r > 0:
            sflag = work["sflag"][0]
            for slot in range(D):
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=False)
                _emit_xor_reg_ctrl(b, sflag, stack_vals[slot], delta)
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=True)
        # Handle rep == 1: compute sig[0]^-1 into ainv, XOR into delta controlled on rep, uncompute ainv!
        emit_gf12_inv_and_clear(b, sig[0], ainv, sc18, tmp, uncompute=False)
        _emit_xor_reg_ctrl(b, rep_flags[r], ainv, delta)
        emit_gf12_inv_and_clear(b, sig[0], ainv, sc18, tmp, uncompute=True)
        # NOW delta == 0 GUARANTEED (unless stack overflowed on D slots!)!

        # 8. Clear ret and nz!
        #    Notice: ret == 1 iff (any slot has id == r) for r > 0 (else ret == 0 always)!
        #    And nz == rep ^ ret!
        b.cx(rep_flags[r], nz)
        b.cx(ret, nz)
        if D > 0 and r > 0:
            sflag = work["sflag"][0]
            for slot in range(D):
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=False)
                b.cx(sflag, ret)
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=True)
        else:
            # At r == 0, d == 0 so ret == 0 already!
            pass

        # 9. Update d: if rep: d = -d; d += 1
        _emit_ctrl_negate_2s(b, rep_flags[r], d_reg)
        _inc_d = work["one"][0]
        b.x(_inc_d)
        _emit_ctrl_inc_dec(b, _inc_d, d_reg, sub=False)
        b.x(_inc_d)


def _emit_bm_reverse_clean(
    b: km.CircuitBuilder,
    S: list[list[km.q]],
    sig: list[list[km.q]],
    tau: list[list[km.q]],
    d_reg: list[km.q],
    rep_flags: list[km.q],
    stack_ids: list[list[km.q]],
    stack_vals: list[list[km.q]],
    ell: int,
    n: int,
    adaptive_margin: int | None,
    tmp: km.q,
    sc18: list[km.q],
    work: dict[str, list[km.q]],
) -> None:
    """Exact reverse of _emit_bm_forward_clean! Restores S, sig, tau, d, rep, stack to initial state."""
    delta = work["delta"]
    alpha = work["alpha"]
    ainv = work["ainv"]
    mult = work["mult"]
    nz = work["nz"][0]
    ret = work["ret"][0]
    D = len(stack_ids)
    d_sign = d_reg[-1]

    for r in range(n - 1, -1, -1):
        k_r = _bm_round_k(r, ell, adaptive_margin)
        k_lim = min(k_r + 1, r + 1)

        # 9^-1. Undo d update: d -= 1; if rep: d = -d
        _inc_d = work["one"][0]
        b.x(_inc_d)
        _emit_ctrl_inc_dec(b, _inc_d, d_reg, sub=True)
        b.x(_inc_d)
        _emit_ctrl_negate_2s(b, rep_flags[r], d_reg)

        # 8^-1. Recover ret (from stack id == r) and nz (= rep ^ ret)!
        if D > 0 and r > 0:
            sflag = work["sflag"][0]
            for slot in range(D):
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=False)
                b.cx(sflag, ret)
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=True)
        b.cx(rep_flags[r], nz)
        b.cx(ret, nz)

        # 7^-1. Recover delta!
        emit_gf12_inv_and_clear(b, sig[0], ainv, sc18, tmp, uncompute=False)
        _emit_xor_reg_ctrl(b, rep_flags[r], ainv, delta)
        emit_gf12_inv_and_clear(b, sig[0], ainv, sc18, tmp, uncompute=True)
        if D > 0 and r > 0:
            sflag = work["sflag"][0]
            for slot in range(D):
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=False)
                _emit_xor_reg_ctrl(b, sflag, stack_vals[slot], delta)
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=True)

        # 6^-1. Exact dagger of forward push using full[0..D-1] (0 phase kickback!)
        if D > 0 and r > 0:
            pushed = work["pushed"][0]
            sflag = work["sflag"][0]
            p_tmp = work["ptmp"][0]
            full = work["full"]
            for slot in range(D):
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=False)
                b.cx(sflag, pushed)
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=True)
            for slot in range(D - 1, -1, -1):
                _emit_eq_const(b, stack_ids[slot], r, sflag, uncompute=False)
                b.cx(sflag, pushed)
                b.cx(sflag, full[slot])
                _emit_xor_reg_ctrl(b, sflag, delta, stack_vals[slot])
                for bi in range(len(stack_ids[slot])):
                    if (r >> bi) & 1:
                        b.cx(sflag, stack_ids[slot][bi])
                b.x(full[slot])
                b.x(pushed)
                b.init_and(ret, pushed, p_tmp)
                b.del_and(p_tmp, full[slot], sflag)
                b.del_and(ret, pushed, p_tmp)
                b.x(pushed)
                b.x(full[slot])

        # 5^-1. Recompute alpha, ainv, mult (using sig_old[0] = rep ? tau[0] : sig[0])
        _emit_cswap_reg(b, rep_flags[r], sig[0], tau[0])
        emit_bilinear_xor(b, delta, sig[0], alpha, GF12_TERMS, tmp)
        _emit_cswap_reg(b, rep_flags[r], sig[0], tau[0])
        emit_gf12_inv_and_clear(b, alpha, ainv, sc18, tmp, uncompute=False)
        _emit_xor_reg_ctrl(b, rep_flags[r], ainv, mult)
        _emit_xor_reg_ctrl(b, ret, alpha, mult)

        # 4^-1. Undo shared update and CSWAP!
        for i in range(k_r + 1):
            emit_bilinear_xor(b, mult, tau[i], sig[i], GF12_TERMS, tmp)
        for i in range(k_r + 1):
            _emit_cswap_reg(b, rep_flags[r], sig[i], tau[i])

        # 3^-1. Clear mult, ainv, alpha (sig[0] is now sig_old[0]!)
        _emit_xor_reg_ctrl(b, ret, alpha, mult)
        _emit_xor_reg_ctrl(b, rep_flags[r], ainv, mult)
        emit_gf12_inv_and_clear(b, alpha, ainv, sc18, tmp, uncompute=True)
        emit_bilinear_xor(b, delta, sig[0], alpha, GF12_TERMS, tmp)

        # 2^-1. Clear ret, rep, nz!
        b.del_and(nz, d_sign, ret)
        b.x(d_sign)
        b.del_and(nz, d_sign, rep_flags[r])
        b.x(d_sign)
        _emit_is_nonzero(b, delta, nz, uncompute=True)

        # 1^-1. Clear delta!
        for i in range(k_lim):
            emit_bilinear_xor(b, sig[i], S[r - i], delta, GF12_TERMS, tmp)

        # Unshift tau!
        tau[:] = tau[1:] + [tau[0]]

    b.x(tau[0][0])
    b.x(sig[0][0])


# ---------------------------------------------------------------------------
# Stage 3: In-place omega (S[0..ell-1] -> omega, S[ell..n-1] -> 0)
# ---------------------------------------------------------------------------

def _emit_inplace_omega(b: km.CircuitBuilder, S: list[list[km.q]], sig: list[list[km.q]],
                        ell: int, n: int, tmp: km.q, *, reverse: bool = False) -> None:
    """Assuming sig[0] == 1 (normalized): transform S[0..n-1] <-> (omega[0..ell-1], 0..0)."""
    if not reverse:
        # k runs DOWN from n-1 to 1 so earlier S[k-i] are untouched when computing S[k]!
        for k in range(n - 1, 0, -1):
            for i in range(1, min(k, ell) + 1):
                emit_bilinear_xor(b, sig[i], S[k - i], S[k], GF12_TERMS, tmp)
    else:
        for k in range(1, n):
            for i in range(1, min(k, ell) + 1):
                emit_bilinear_xor(b, sig[i], S[k - i], S[k], GF12_TERMS, tmp)


# ---------------------------------------------------------------------------
# Stage 4: In-place parked-q half-degree EEA on (E, O) -> (A, B) in S[ell..n-1]
# ---------------------------------------------------------------------------

def _emit_half_eea_and_ab(
    b: km.CircuitBuilder,
    sig: list[list[km.q]],
    ab_pool: list[list[km.q]],
    flags: dict[str, list[km.q]],
    H: int,
    tmp: km.q,
    sc18: list[km.q],
    work: dict[str, list[km.q]],
    *,
    reverse: bool = False,
) -> None:
    """Transform sig[0..2H-1] <-> parked (c, qs) and ab_pool[0..2H-2] (0s) <-> (A, B).

    Note: for ell=35, H=18, len(sig)=36, len(ab_pool)=35 (S[35..69])!
    On reverse=True: restores ab_pool to 0s and sig to original sigma!
    """
    assert len(sig) == 2 * H and len(ab_pool) >= 2 * H - 1
    r0 = [sig[2 * i] for i in range(H)]      # E
    r1 = [sig[2 * i + 1] for i in range(H)]  # O
    # A has length H (indices 0..H-1, deg <= H-1), B has length H (deg <= H-1)?
    # Wait: ab_pool has 2H - 1 regs (35 for H=18). Allocate 1 extra reg if needed (only 12 qubits)
    # so A (H) and B (H) are completely symmetric!
    A = ab_pool[:H]
    B = ab_pool[H:2 * H]  # caller ensures len == 2*H (use 12-qubit spare if len(S[ell:]) == 2H-1)

    sw17 = flags["sw17"][0]
    sw17_2 = flags["sw17_2"][0]
    act = flags["act"]  # length H-1 (for m = H-2 down to 0)
    inv_buf = work["ainv"]
    q_tmp = work["alpha"]
    nz1 = work["nz"][0]
    nz2 = work["ret"][0]

    def _fwd_step_park():
        # Step m = H-1:
        _emit_is_nonzero(b, r1[H - 1], nz1, uncompute=False)
        _emit_is_nonzero(b, r0[H - 1], nz2, uncompute=False)
        b.x(nz1)
        b.init_and(nz1, nz2, sw17)
        b.x(nz1)
        _emit_is_nonzero(b, r0[H - 1], nz2, uncompute=True)
        _emit_is_nonzero(b, r1[H - 1], nz1, uncompute=True)
        for i in range(H):
            _emit_cswap_reg(b, sw17, r0[i], r1[i])

        _emit_is_nonzero(b, r1[H - 1], sw17_2, uncompute=False)
        emit_gf12_inv_and_clear(b, r1[H - 1], inv_buf, sc18, tmp, uncompute=False)
        emit_bilinear_xor(b, r0[H - 1], inv_buf, q_tmp, GF12_TERMS, tmp)
        emit_gf12_inv_and_clear(b, r1[H - 1], inv_buf, sc18, tmp, uncompute=True)
        # r0[0..H-1] ^= q_tmp * r1[0..H-1] (clears r0[H-1]!)
        for i in range(H):
            emit_bilinear_xor(b, q_tmp, r1[i], r0[i], GF12_TERMS, tmp)
        # Park q_tmp in r0[H-1]!
        for k in range(12):
            b.cx(q_tmp[k], r0[H - 1][k])
        # Clear q_tmp using r0[H-1]!
        for k in range(12):
            b.cx(r0[H - 1][k], q_tmp[k])
        # Swap r0[0..H-1], r1[0..H-1] conditioned on sw17_2 (pins q17 in r1[H-1]!)
        for i in range(H):
            _emit_cswap_reg(b, sw17_2, r0[i], r1[i])

        # Steps m = H-2 down to 0
        for m in range(H - 2, -1, -1):
            _emit_is_nonzero(b, r1[m], act[m], uncompute=False)
            emit_gf12_inv_and_clear(b, r1[m], inv_buf, sc18, tmp, uncompute=False)
            # q1 = r0[m+1] * inv(r1[m]) (0 when act[m]==0 since inv(0)==0!)
            emit_bilinear_xor(b, r0[m + 1], inv_buf, q_tmp, GF12_TERMS, tmp)
            for i in range(m + 1):
                emit_bilinear_xor(b, q_tmp, r1[i], r0[i + 1], GF12_TERMS, tmp)
            # Park q1 in r0[m+1] (zeroed when act[m]==1!) & clear q_tmp!
            _emit_xor_reg_ctrl(b, act[m], q_tmp, r0[m + 1])
            _emit_xor_reg_ctrl(b, act[m], r0[m + 1], q_tmp)

            # q0 = r0[m] * inv(r1[m])
            emit_bilinear_xor(b, r0[m], inv_buf, q_tmp, GF12_TERMS, tmp)
            for i in range(m + 1):
                emit_bilinear_xor(b, q_tmp, r1[i], r0[i], GF12_TERMS, tmp)
            # Park q0 in r0[m] & clear q_tmp!
            _emit_xor_reg_ctrl(b, act[m], q_tmp, r0[m])
            _emit_xor_reg_ctrl(b, act[m], r0[m], q_tmp)
            emit_gf12_inv_and_clear(b, r1[m], inv_buf, sc18, tmp, uncompute=True)

            # CSWAP r0[0..m], r1[0..m] (pins q1 in r0[m+1] AND q0 in r1[m]!)
            for i in range(m + 1):
                _emit_cswap_reg(b, act[m], r0[i], r1[i])

    def _rev_step_unpark():
        for m in range(H - 1):
            for i in range(m + 1):
                _emit_cswap_reg(b, act[m], r0[i], r1[i])
            emit_gf12_inv_and_clear(b, r1[m], inv_buf, sc18, tmp, uncompute=False)
            _emit_xor_reg_ctrl(b, act[m], r0[m], q_tmp)
            _emit_xor_reg_ctrl(b, act[m], q_tmp, r0[m])
            for i in range(m + 1):
                emit_bilinear_xor(b, q_tmp, r1[i], r0[i], GF12_TERMS, tmp)
            emit_bilinear_xor(b, r0[m], inv_buf, q_tmp, GF12_TERMS, tmp)

            _emit_xor_reg_ctrl(b, act[m], r0[m + 1], q_tmp)
            _emit_xor_reg_ctrl(b, act[m], q_tmp, r0[m + 1])
            for i in range(m + 1):
                emit_bilinear_xor(b, q_tmp, r1[i], r0[i + 1], GF12_TERMS, tmp)
            emit_bilinear_xor(b, r0[m + 1], inv_buf, q_tmp, GF12_TERMS, tmp)
            emit_gf12_inv_and_clear(b, r1[m], inv_buf, sc18, tmp, uncompute=True)
            _emit_is_nonzero(b, r1[m], act[m], uncompute=True)

        for i in range(H):
            _emit_cswap_reg(b, sw17_2, r0[i], r1[i])
        for k in range(12):
            b.cx(r0[H - 1][k], q_tmp[k])
        for k in range(12):
            b.cx(q_tmp[k], r0[H - 1][k])
        for i in range(H):
            emit_bilinear_xor(b, q_tmp, r1[i], r0[i], GF12_TERMS, tmp)
        emit_gf12_inv_and_clear(b, r1[H - 1], inv_buf, sc18, tmp, uncompute=False)
        emit_bilinear_xor(b, r0[H - 1], inv_buf, q_tmp, GF12_TERMS, tmp)
        emit_gf12_inv_and_clear(b, r1[H - 1], inv_buf, sc18, tmp, uncompute=True)
        _emit_is_nonzero(b, r1[H - 1], sw17_2, uncompute=True)

        for i in range(H):
            _emit_cswap_reg(b, sw17, r0[i], r1[i])
        _emit_is_nonzero(b, r1[H - 1], nz1, uncompute=False)
        _emit_is_nonzero(b, r0[H - 1], nz2, uncompute=False)
        b.x(nz1)
        b.del_and(nz1, nz2, sw17)
        b.x(nz1)
        _emit_is_nonzero(b, r0[H - 1], nz2, uncompute=True)
        _emit_is_nonzero(b, r1[H - 1], nz1, uncompute=True)

    def _ab_back_subst(*, rev: bool):
        if not rev:
            # Compute A[0] ^= inv(r0[0]) cleanly leaving sc18 = 0!
            emit_gf12_inv_and_clear(b, r0[0], inv_buf, sc18, tmp, uncompute=False)
            for k in range(12):
                b.cx(inv_buf[k], A[0][k])
            emit_gf12_inv_and_clear(b, r0[0], inv_buf, sc18, tmp, uncompute=True)
            for m in range(H - 1):
                q0_reg = r1[m]
                q1_reg = r0[m + 1]
                for i in range(m):
                    emit_bilinear_xor(b, q0_reg, B[i], A[i], GF12_TERMS, tmp)
                    emit_bilinear_xor(b, q1_reg, B[i], A[i + 1], GF12_TERMS, tmp)
                for i in range(m + 1):
                    _emit_cswap_reg(b, act[m], A[i], B[i])
            for i in range(H):
                emit_bilinear_xor(b, r1[H - 1], B[i], A[i], GF12_TERMS, tmp)
            for i in range(H):
                _emit_cswap_reg(b, sw17_2, A[i], B[i])
            for i in range(H):
                _emit_cswap_reg(b, sw17, A[i], B[i])
        else:
            for i in range(H):
                _emit_cswap_reg(b, sw17, A[i], B[i])
            for i in range(H):
                _emit_cswap_reg(b, sw17_2, A[i], B[i])
            for i in range(H):
                emit_bilinear_xor(b, r1[H - 1], B[i], A[i], GF12_TERMS, tmp)
            for m in range(H - 2, -1, -1):
                q0_reg = r1[m]
                q1_reg = r0[m + 1]
                for i in range(m + 1):
                    _emit_cswap_reg(b, act[m], A[i], B[i])
                for i in range(m):
                    emit_bilinear_xor(b, q1_reg, B[i], A[i + 1], GF12_TERMS, tmp)
                    emit_bilinear_xor(b, q0_reg, B[i], A[i], GF12_TERMS, tmp)
            emit_gf12_inv_and_clear(b, r0[0], inv_buf, sc18, tmp, uncompute=False)
            for k in range(12):
                b.cx(inv_buf[k], A[0][k])
            emit_gf12_inv_and_clear(b, r0[0], inv_buf, sc18, tmp, uncompute=True)

    if not reverse:
        # 1. Transform sig -> (E, O) in place via Frobenius sqrt!
        for i in range(2 * H):
            emit_linear_inplace(b, sig[i], SQRT_MAT)
        # 2. Park quotients in sig!
        _fwd_step_park()
        # 3. Back-substitute (A, B) into ab_pool!
        _ab_back_subst(rev=False)
    else:
        _ab_back_subst(rev=True)
        _rev_step_unpark()
        for i in range(2 * H):
            emit_linear_inplace(b, sig[i], SQ_MAT)


# ---------------------------------------------------------------------------
# Full End-to-End DQI Builder!
# ---------------------------------------------------------------------------

def build_dqi_circuit(
    *,
    m: int = 4095,
    n: int = 70,
    ell: int = 35,
    adaptive_margin: int | None = 2,
    stack_depth: int = 2,
    progress: bool = False,
) -> km.Circuit:
    """Build the complete reversible DQI Reed-Solomon syndrome decoder circuit."""
    assert n == 2 * ell
    H = ell // 2 + 1  # For ell=35 -> H=18 (2H=36 = ell+1); for ell=3 -> H=2 (2H=4 = ell+1)
    assert 2 * H == ell + 1, "Currently supports odd ell (like 3, 7, 35)"
    t0 = time.perf_counter()

    F = km.GF2Field(12)
    alpha_tower = _apply_mat_vec(TO_TOWER, F.primitive_element, 12)
    alpha_inv_tower = gf12_inv(alpha_tower)

    b = km.CircuitBuilder()
    S = [list(b.create_quantum_register(12, f"S{i}")) for i in range(n)]
    E_bits = [list(b.create_classical_register(12, f"E{j}")) for j in range(m)]

    # Workspace allocation
    sig = [list(b.alloc_qubits(12)) for _ in range(ell + 1)]
    tau = [list(b.alloc_qubits(12)) for _ in range(ell + 1)]
    d_bits = (n + 1).bit_length() + 1  # e.g. 8 bits signed for n=70
    d_reg = list(b.alloc_qubits(d_bits))
    rep_flags = list(b.alloc_qubits(n))
    id_bits = max(2, (n).bit_length())  # 7 bits for n=70
    stack_ids = [list(b.alloc_qubits(id_bits)) for _ in range(stack_depth)]
    stack_vals = [list(b.alloc_qubits(12)) for _ in range(stack_depth)]

    # EEA flags & 1 spare reg for symmetric (A, B) of length 2H (S[ell..n-1] has 2H-1!)
    eea_flags = {
        "sw17": list(b.alloc_qubits(1)),
        "sw17_2": list(b.alloc_qubits(1)),
        "act": list(b.alloc_qubits(H - 1)),
    }
    ab_spare = list(b.alloc_qubits(12))

    # Shared scratch
    tmp = b.alloc_qubits(1)[0]
    sc18 = list(b.alloc_qubits(18))
    work = {
        "delta": list(b.alloc_qubits(12)),
        "alpha": list(b.alloc_qubits(12)),
        "ainv": list(b.alloc_qubits(12)),
        "mult": list(b.alloc_qubits(12)),
        "t12": list(b.alloc_qubits(12)),
        "nz": list(b.alloc_qubits(1)),
        "ret": list(b.alloc_qubits(1)),
        "pushed": list(b.alloc_qubits(1)),
        "sflag": list(b.alloc_qubits(1)),
        "ptmp": list(b.alloc_qubits(1)),
        "phere": list(b.alloc_qubits(1)),
        "one": list(b.alloc_qubits(1)),
        "full": list(b.alloc_qubits(max(1, stack_depth))),
    }

    # Stage 1: std -> tower basis on S[0..n-1]
    for i in range(n):
        emit_linear_inplace(b, S[i], TO_TOWER)

    # Stage 2: Forward Rescaled BM
    _emit_bm_forward_clean(b, S, sig, tau, d_reg, rep_flags, stack_ids, stack_vals,
                           ell, n, adaptive_margin, tmp, sc18, work)
    if progress:
        print(f"  Stage 2 (BM fwd) built in {time.perf_counter()-t0:.2f}s")

    # Normalize sig by sig[0]^-1 so sig[0] == 1!
    # Keep s0 = sig[0] in sig0_save (work["t12"]), set sig[0] = 1, compute s0^-1 temporarily in work["ainv"].
    sig0_save = work["t12"]
    for k in range(12):
        b.swap(sig[0][k], sig0_save[k])
    b.x(sig[0][0])
    emit_gf12_inv_and_clear(b, sig0_save, work["ainv"], sc18, tmp, uncompute=False)
    for i in range(1, ell + 1):
        emit_bilinear_xor(b, sig[i], work["ainv"], work["alpha"], GF12_TERMS, tmp)
        for k in range(12):
            b.swap(sig[i][k], work["alpha"][k])
        emit_bilinear_xor(b, sig[i], sig0_save, work["alpha"], GF12_TERMS, tmp)
    emit_gf12_inv_and_clear(b, sig0_save, work["ainv"], sc18, tmp, uncompute=True)

    # Stage 3: In-place omega (S[0..ell-1] -> omega, S[ell..n-1] -> 0)
    _emit_inplace_omega(b, S, sig, ell, n, tmp, reverse=False)
    if progress:
        print(f"  Stage 3 (omega) built in {time.perf_counter()-t0:.2f}s")

    # Stage 4: In-place parked-q half-degree EEA -> (A, B) in ab_pool = S[ell..n-1] + [ab_spare]
    ab_pool = S[ell:n] + [ab_spare]
    _emit_half_eea_and_ab(b, sig, ab_pool, eea_flags, H, tmp, sc18, work, reverse=False)
    if progress:
        print(f"  Stage 4 (half-EEA) built in {time.perf_counter()-t0:.2f}s")

    # Stage 5: Phase-only Chien scan over j = 0..m-1!
    #   WAIT: Remember sig[0..2H-1] was replaced by parked (c, qs) during Stage 4!
    #   So we CANNOT evaluate sig(beta_j) from sig right now unless we either:
    #     (a) Keep A, B in ab_pool, UNPARK sig (restoring E, O -> sig!) — costs +16kT, 0 qubits!
    #     (b) OR just evaluate sig(beta_j) from E, O? Still needs unparking sig!
    #   YES!! Look at how clean (a) is:
    #     _rev_step_unpark() restores E, O cleanly in sig while leaving (A, B) in ab_pool!!
    #     Then we run Chien scan directly on (sig, om, A, B)!
    #     WAIT: Wait — unparking sig loses qs, so after Chien we can't uncompute (A, B) without re-parking!
    #     So just: unpark -> Chien -> re-park -> uncompute (A, B) -> unpark!
    #     (Wait: costs only +32kT total out of 440kT, and keeps ZERO extra 420-qubit sig copy!)
    #     Wait: OR evaluate sig(beta_j) from `A, B`? NO: A*E + B*O = 1 doesn't uniquely give sig.
    #     Better: simply do unpark_only -> Chien -> repark_only!
    r0 = [sig[2 * i] for i in range(H)]
    r1 = [sig[2 * i + 1] for i in range(H)]
    sw17 = eea_flags["sw17"][0]
    sw17_2 = eea_flags["sw17_2"][0]
    act = eea_flags["act"]
    inv_buf = work["ainv"]
    q_tmp = work["alpha"]
    nz1 = work["nz"][0]
    nz2 = work["ret"][0]

    def _unpark_only():
        for mm in range(H - 1):
            for i in range(mm + 1):
                _emit_cswap_reg(b, act[mm], r0[i], r1[i])
            emit_gf12_inv_and_clear(b, r1[mm], inv_buf, sc18, tmp, uncompute=False)
            _emit_xor_reg_ctrl(b, act[mm], r0[mm], q_tmp)
            _emit_xor_reg_ctrl(b, act[mm], q_tmp, r0[mm])
            for i in range(mm + 1):
                emit_bilinear_xor(b, q_tmp, r1[i], r0[i], GF12_TERMS, tmp)
            emit_bilinear_xor(b, r0[mm], inv_buf, q_tmp, GF12_TERMS, tmp)
            _emit_xor_reg_ctrl(b, act[mm], r0[mm + 1], q_tmp)
            _emit_xor_reg_ctrl(b, act[mm], q_tmp, r0[mm + 1])
            for i in range(mm + 1):
                emit_bilinear_xor(b, q_tmp, r1[i], r0[i + 1], GF12_TERMS, tmp)
            emit_bilinear_xor(b, r0[mm + 1], inv_buf, q_tmp, GF12_TERMS, tmp)
            emit_gf12_inv_and_clear(b, r1[mm], inv_buf, sc18, tmp, uncompute=True)
            _emit_is_nonzero(b, r1[mm], act[mm], uncompute=False)  # Wait: keep act flags? Leave act[mm] intact!
        # Wait: cleaner: don't toggle act/sw17 during unpark_only (since we re-park right after Chien!).
        # Re-writing cleanly without toggling flags below!

    # Actually let's use exact flag-preserving unpark/repark helpers!
    def _unpark_preserve_flags():
        for mm in range(H - 1):
            for i in range(mm + 1):
                _emit_cswap_reg(b, act[mm], r0[i], r1[i])
            emit_gf12_inv_and_clear(b, r1[mm], inv_buf, sc18, tmp, uncompute=False)
            _emit_xor_reg_ctrl(b, act[mm], r0[mm], q_tmp)
            _emit_xor_reg_ctrl(b, act[mm], q_tmp, r0[mm])
            for i in range(mm + 1):
                emit_bilinear_xor(b, q_tmp, r1[i], r0[i], GF12_TERMS, tmp)
            emit_bilinear_xor(b, r0[mm], inv_buf, q_tmp, GF12_TERMS, tmp)
            _emit_xor_reg_ctrl(b, act[mm], r0[mm + 1], q_tmp)
            _emit_xor_reg_ctrl(b, act[mm], q_tmp, r0[mm + 1])
            for i in range(mm + 1):
                emit_bilinear_xor(b, q_tmp, r1[i], r0[i + 1], GF12_TERMS, tmp)
            emit_bilinear_xor(b, r0[mm + 1], inv_buf, q_tmp, GF12_TERMS, tmp)
            emit_gf12_inv_and_clear(b, r1[mm], inv_buf, sc18, tmp, uncompute=True)
        for i in range(H):
            _emit_cswap_reg(b, sw17_2, r0[i], r1[i])
        for k in range(12):
            b.cx(r0[H - 1][k], q_tmp[k])
        for k in range(12):
            b.cx(q_tmp[k], r0[H - 1][k])
        for i in range(H):
            emit_bilinear_xor(b, q_tmp, r1[i], r0[i], GF12_TERMS, tmp)
        emit_gf12_inv_and_clear(b, r1[H - 1], inv_buf, sc18, tmp, uncompute=False)
        emit_bilinear_xor(b, r0[H - 1], inv_buf, q_tmp, GF12_TERMS, tmp)
        emit_gf12_inv_and_clear(b, r1[H - 1], inv_buf, sc18, tmp, uncompute=True)
        for i in range(H):
            _emit_cswap_reg(b, sw17, r0[i], r1[i])
        for i in range(2 * H):
            emit_linear_inplace(b, sig[i], SQ_MAT)

    def _repark_preserve_flags():
        for i in range(2 * H):
            emit_linear_inplace(b, sig[i], SQRT_MAT)
        for i in range(H):
            _emit_cswap_reg(b, sw17, r0[i], r1[i])
        emit_gf12_inv_and_clear(b, r1[H - 1], inv_buf, sc18, tmp, uncompute=False)
        emit_bilinear_xor(b, r0[H - 1], inv_buf, q_tmp, GF12_TERMS, tmp)
        emit_gf12_inv_and_clear(b, r1[H - 1], inv_buf, sc18, tmp, uncompute=True)
        for i in range(H):
            emit_bilinear_xor(b, q_tmp, r1[i], r0[i], GF12_TERMS, tmp)
        for k in range(12):
            b.cx(q_tmp[k], r0[H - 1][k])
        for k in range(12):
            b.cx(r0[H - 1][k], q_tmp[k])
        for i in range(H):
            _emit_cswap_reg(b, sw17_2, r0[i], r1[i])
        for mm in range(H - 2, -1, -1):
            emit_gf12_inv_and_clear(b, r1[mm], inv_buf, sc18, tmp, uncompute=False)
            emit_bilinear_xor(b, r0[mm + 1], inv_buf, q_tmp, GF12_TERMS, tmp)
            for i in range(m_ := mm + 1):
                emit_bilinear_xor(b, q_tmp, r1[i], r0[i + 1], GF12_TERMS, tmp)
            _emit_xor_reg_ctrl(b, act[mm], q_tmp, r0[mm + 1])
            _emit_xor_reg_ctrl(b, act[mm], r0[mm + 1], q_tmp)
            emit_bilinear_xor(b, r0[mm], inv_buf, q_tmp, GF12_TERMS, tmp)
            for i in range(mm + 1):
                emit_bilinear_xor(b, q_tmp, r1[i], r0[i], GF12_TERMS, tmp)
            _emit_xor_reg_ctrl(b, act[mm], q_tmp, r0[mm])
            _emit_xor_reg_ctrl(b, act[mm], r0[mm], q_tmp)
            emit_gf12_inv_and_clear(b, r1[mm], inv_buf, sc18, tmp, uncompute=True)
            for i in range(mm + 1):
                _emit_cswap_reg(b, act[mm], r0[i], r1[i])

    # Unpark sig while keeping (A, B) in ab_pool!
    _unpark_preserve_flags()

    # Chien scan over j = 0..m-1!
    # Note: instead of recomputing full matrix sums per j, advance each coeff in-place by alpha^-i!
    # Even faster in circuit size: start at j=0 (z=1), advance sig[i] *= alpha^-i, om[i] *= alpha^-i,
    # A[i] *= alpha^-i, B[i] *= alpha^-i at each step j! (Only 12-bit linear map per reg, 0 Toffolis!)
    # Wait: after m steps, total shift is alpha^(-i*m); for m=4095, alpha^-4095 == 1 automatically!
    # For general m < 4095, undo by multiplying each reg by alpha^(i*m) (pure CNOTs!).
    om = S[:ell]
    A = ab_pool[:H]
    B = ab_pool[H:2 * H]
    ev_sig = work["delta"]
    ev_om = work["alpha"]
    ev_psi = work["ainv"]
    ev_a = work["mult"]
    flag = work["nz"][0]
    c_cbits = list(b.alloc_bits(12))

    # Precompute CNOT advancement matrices for alpha^-i (i = 1..ell)
    ainv_pows = [1] * (ell + 1)
    for i in range(1, ell + 1):
        ainv_pows[i] = gf12_mul(ainv_pows[i - 1], alpha_inv_tower)
    adv_mats = [None] + [_mul_const_matrix(ainv_pows[i]) for i in range(1, ell + 1)]
    # Precompute z^1 = alpha^-j for Psi = B^2 + z * A^2
    z_cur = 1
    for j in range(m):
        # Sum coeffs directly into ev_sig, ev_om, ev_a, ev_psi (pure XORs — 12 CNOTs per reg!)
        for reg in sig:
            for k in range(12):
                b.cx(reg[k], ev_sig[k])
        for reg in om:
            for k in range(12):
                b.cx(reg[k], ev_om[k])
        for reg in A:
            for k in range(12):
                b.cx(reg[k], ev_a[k])
        for reg in B:
            for k in range(12):
                b.cx(reg[k], ev_psi[k])

        # Transform ev_psi -> ev_psi^2, ev_a -> z_cur * ev_a^2, XOR into ev_psi!
        emit_linear_inplace(b, ev_psi, SQ_MAT)
        if z_cur == 1:
            emit_linear_inplace(b, ev_a, SQ_MAT)
        else:
            from gf2_12_opt import _gf2_mat_mul
            emit_linear_inplace(b, ev_a, _gf2_mat_mul(_mul_const_matrix(z_cur), SQ_MAT, 12))
        for k in range(12):
            b.cx(ev_a[k], ev_psi[k])

        # Check flag = (ev_sig == 0) (11 Toffolis!)
        _emit_is_zero(b, ev_sig, flag, uncompute=False)

        # Apply Forney 1-bit phase (12 Toffolis!)
        _emit_forney_phase_at_pos(b, flag, ev_om, ev_psi, E_bits[j], c_cbits, tmp)

        # Uncompute flag (0 Toffolis via del_and!)
        _emit_is_zero(b, ev_sig, flag, uncompute=True)

        # Uncompute ev_psi, ev_a, ev_om, ev_sig!
        for k in range(12):
            b.cx(ev_a[k], ev_psi[k])
        from gf2_12_opt import _gf2_mat_inv, _gf2_mat_mul
        if z_cur == 1:
            emit_linear_inplace(b, ev_a, _gf2_mat_inv(SQ_MAT, 12))
        else:
            mz_sq = _gf2_mat_mul(_mul_const_matrix(z_cur), SQ_MAT, 12)
            emit_linear_inplace(b, ev_a, _gf2_mat_inv(mz_sq, 12))
        emit_linear_inplace(b, ev_psi, _gf2_mat_inv(SQ_MAT, 12))
        for reg in B:
            for k in range(12):
                b.cx(reg[k], ev_psi[k])
        for reg in A:
            for k in range(12):
                b.cx(reg[k], ev_a[k])
        for reg in om:
            for k in range(12):
                b.cx(reg[k], ev_om[k])
        for reg in sig:
            for k in range(12):
                b.cx(reg[k], ev_sig[k])

        # Advance regs by alpha^-i (pure CNOTs!)
        for i in range(1, ell + 1):
            emit_linear_inplace(b, sig[i], adv_mats[i])
        for i in range(1, ell):
            emit_linear_inplace(b, om[i], adv_mats[i])
        for i in range(1, H):
            emit_linear_inplace(b, A[i], adv_mats[i])
            emit_linear_inplace(b, B[i], adv_mats[i])
        z_cur = gf12_mul(z_cur, alpha_inv_tower)

    # Restore exact polynomial coefficients after m steps (no-op if m == 4095!)
    if m % 4095 != 0:
        from gf2_12_opt import gf12_pow
        for i in range(1, ell + 1):
            emit_linear_inplace(b, sig[i], _mul_const_matrix(gf12_pow(alpha_tower, (i * m) % 4095)))
        for i in range(1, ell):
            emit_linear_inplace(b, om[i], _mul_const_matrix(gf12_pow(alpha_tower, (i * m) % 4095)))
        for i in range(1, H):
            mat_r = _mul_const_matrix(gf12_pow(alpha_tower, (i * m) % 4095))
            emit_linear_inplace(b, A[i], mat_r)
            emit_linear_inplace(b, B[i], mat_r)

    if progress:
        print(f"  Stage 5 (Chien {m} pos) built in {time.perf_counter()-t0:.2f}s")

    # Re-park sig, then reverse Stage 4 -> Stage 3 -> unnormalize sig -> Stage 2 -> Stage 1!
    _repark_preserve_flags()
    _emit_half_eea_and_ab(b, sig, ab_pool, eea_flags, H, tmp, sc18, work, reverse=True)
    _emit_inplace_omega(b, S, sig, ell, n, tmp, reverse=True)

    # Unnormalize sig!
    emit_gf12_inv_and_clear(b, sig0_save, work["ainv"], sc18, tmp, uncompute=False)
    for i in range(1, ell + 1):
        emit_bilinear_xor(b, sig[i], sig0_save, work["alpha"], GF12_TERMS, tmp)
        for k in range(12):
            b.swap(sig[i][k], work["alpha"][k])
        emit_bilinear_xor(b, sig[i], work["ainv"], work["alpha"], GF12_TERMS, tmp)
    emit_gf12_inv_and_clear(b, sig0_save, work["ainv"], sc18, tmp, uncompute=True)
    b.x(sig[0][0])
    for k in range(12):
        b.swap(sig[0][k], sig0_save[k])

    _emit_bm_reverse_clean(b, S, sig, tau, d_reg, rep_flags, stack_ids, stack_vals,
                           ell, n, adaptive_margin, tmp, sc18, work)

    for i in range(n):
        emit_linear_inplace(b, S[i], TO_STD)

    if progress:
        print(f"  Total build time: {time.perf_counter()-t0:.2f}s")
    return b.finish_circuit()


def verify_small_dqi() -> None:
    """Exact end-to-end kickmix test on (m=15, n=6, ell=3) over GF(2^12)!"""
    import random
    from verifiers import FieldTables, _values_to_bool_matrix
    m, n, ell = 15, 6, 3
    print(f"Building small DQI test circuit (m={m}, n={n}, ell={ell})...")
    c = build_dqi_circuit(m=m, n=n, ell=ell, adaptive_margin=None, stack_depth=2, progress=True)
    st = c.operation_statistics()
    print(f"  Q={c.num_qubits}, Toff={st.num_toffoli_like}, ops={len(c)}")

    F = km.GF2Field(12)
    tables = FieldTables(F)
    rng = np.random.default_rng(123)
    bs = 256
    syn = np.zeros((bs, n), dtype=np.int32)
    mbuc = rng.integers(0, 4096, size=(bs, m), dtype=np.int32)
    exp_ph = np.zeros(bs, dtype=bool)
    for sh in range(bs):
        w = int(rng.integers(0, ell + 1))
        if w == 0:
            continue
        pos = rng.choice(m, size=w, replace=False)
        vals = rng.integers(1, 4096, size=w, dtype=np.int32)
        p = 0
        for pi, vi in zip(pos, vals):
            p ^= (int(vi) & int(mbuc[sh, int(pi)])).bit_count() & 1
            lv = int(tables.log[int(vi)])
            for si in range(n):
                syn[sh, si] ^= int(tables.antilog[(lv + (si + 1) * int(pi)) % 4095])
        exp_ph[sh] = bool(p)

    sim = km.Simulator(batch_size=bs, seed=77, counting_operations=True)
    regs = dict(c.register_data)
    for i in range(n):
        sim.write_across_shots(regs[f"S{i}"], _values_to_bool_matrix(syn[:, i], 12))
    for j in range(m):
        sim.write_across_shots(regs[f"E{j}"], _values_to_bool_matrix(mbuc[:, j], 12))
    sim.do(c)

    # Check syndromes restored & scratch clean & phases exact!
    syn_ids = set()
    for i in range(n):
        out = sim.read_across_shots(regs[f"S{i}"])
        exp_b = _values_to_bool_matrix(syn[:, i], 12)
        if not np.array_equal(out, exp_b):
            bad_s = np.flatnonzero(np.any(out != exp_b, axis=0))
            print(f"  FAIL: syndrome S{i} mismatch on {len(bad_s)} shots (first={bad_s[0]})")
            return
        for q in regs[f"S{i}"]:
            syn_ids.add(int(str(q)[1:]))
    scratch = [km.q(q) for q in range(c.num_qubits) if q not in syn_ids]
    dirty = sim.read_across_shots(km.array(scratch), out=int)
    if any(dirty):
        for q, v in zip(scratch, dirty):
            if v:
                print(f"  FAIL: scratch {q} dirty mask={hex(v)} (pop={v.bit_count()})")
                break
        return
    pf = sim.read_phase_flipped_across_shots()
    mism = int((pf ^ exp_ph).sum())
    print(f"  Small DQI (m={m}, n={n}, ell={ell}) 256 shots: syn_OK=True, scratch_OK=True, phase_errors={mism}/256")


if __name__ == "__main__":
    verify_small_dqi()
