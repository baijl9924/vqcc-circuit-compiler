# Copyright 2026 baijl9924
# SPDX-License-Identifier: Apache-2.0
"""Local verifiers matching the arXiv:2610.23832 VQCC specifications using kickmix==1.0.0.

Implements exact Fiat-Shamir seeded verification contracts for:
- Benchmark I (invsqrt): exp(2*pi*i*beta/sqrt(x)) on x in [1, 3*(2^10-2)^2],
  64 shots/x (200,540,928 shots), tolerance 2^-24*beta/sqrt(x) turns, k=0.
- Benchmark II (dqi): (-1)^(c . bin(e(s))) for RS(4095, 4025) over GF(2^12),
  102,400 shots, Clopper-Pearson upper bound eps+ at delta=2^-128,
  score R(eps+) * Q^2 * T.

Note: For final Kaggle submissions, always re-verify with the official
competition verifiers from Kaggle's data tab.
"""

from __future__ import annotations

import hashlib
import math
import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from typing import Any

import kickmix as km
import numpy as np
from scipy import optimize, stats

T_PER_TOFFOLI = 4.0
DEFAULT_LOG2_DELTA = -128
BATCH_SIZE = 256
INVSQRT_BATCHES_PER_CHUNK = 64


# ---------------------------------------------------------------------------
# Shared Fiat-Shamir helpers
# ---------------------------------------------------------------------------

def circuit_sha256_bytes(circuit_or_path: km.Circuit | str | os.PathLike) -> str:
    """SHA-256 of canonical .kmb serialization (or raw .kmb file bytes)."""
    if isinstance(circuit_or_path, (str, os.PathLike)):
        with open(circuit_or_path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    # Write to temp path? No: kickmix to_file needs a path, use bytes if available.
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".kmb", delete=True) as tmp:
        circuit_or_path.to_file(tmp.name)
        tmp.seek(0)
        return hashlib.sha256(tmp.read()).hexdigest()


def initial_seed(circuit_hash: str, salt: str = "") -> int:
    digest = hashlib.sha256(f"{salt}:{circuit_hash}".encode("utf-8")).digest()
    return int.from_bytes(digest, "little")


def rotation_t_count(eps: float) -> float:
    """Mixed fallback synthesis T-count from Kliuchnikov et al. (2023)."""
    if not (eps > 0.0):
        raise ValueError(f"rotation_eps must be positive, got {eps}")
    return max(0.0, 0.56 * math.log2(1.0 / eps) + 5.3)


def half_turns_to_units(phase_half_turns: Any) -> int:
    """Convert kickmix read_shot_phase (half-turns in [0, 2)) to uint64 units of 2^-64 turns."""
    # 1 turn = 2 half-turns = 2^64 units -> 1 half-turn = 2^63 units.
    if isinstance(phase_half_turns, int):
        return ((phase_half_turns & 1) << 63) & ((1 << 64) - 1)
    # fractions.Fraction: round to nearest uint64 mod 2^64.
    num = phase_half_turns.numerator
    den = phase_half_turns.denominator
    # Compute round((num * 2^63) / den) mod 2^64
    scaled_num = num << 63
    q, r = divmod(scaled_num, den)
    if (r << 1) >= den:
        q += 1
    return q & ((1 << 64) - 1)


# ---------------------------------------------------------------------------
# Benchmark I: invsqrt
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProblemSpecInvSqrt:
    n_p: int = 10
    beta: int = 1
    precision_bits: int = 24
    shots_per_x: int = 64
    width: int = 22
    max_x: int = 3 * ((1 << 10) - 2) ** 2

    @classmethod
    def for_n_p(cls, n_p: int, shots_per_x: int = 64, precision_bits: int = 24) -> "ProblemSpecInvSqrt":
        return cls(
            n_p=n_p,
            beta=1,
            precision_bits=precision_bits,
            shots_per_x=shots_per_x,
            width=2 * n_p + 2,
            max_x=3 * ((1 << n_p) - 2) ** 2,
        )

    @property
    def num_shots(self) -> int:
        # Round up to multiple of BATCH_SIZE for simulator batches (check exact domain).
        total = self.max_x * self.shots_per_x
        return total


def invsqrt_reference_values(spec: ProblemSpecInvSqrt, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact uint64 target and tolerance (in units of 2^-64 turns) per arXiv:2610.23832.

    target(x) = round(2^64 * beta / sqrt(x)) = (isqrt((1<<130) * beta^2 // x) + 1) >> 1
    tol(x)    = floor(2^(64 - precision_bits) * beta / sqrt(x))
    """
    b2 = spec.beta * spec.beta
    shift_t = 130
    shift_tol = 2 * (64 - spec.precision_bits)
    # Vectorized math.isqrt via Python loop? For 3.13M values, use float64 precheck + exact integer fix!
    x_arr = np.asarray(xs, dtype=np.uint64)
    # Use float64 estimate then refine with exact Newton step or Python isqrt for exactness.
    target = np.empty(len(x_arr), dtype=np.uint64)
    tol = np.empty(len(x_arr), dtype=np.uint64)
    # Exact fast float approximation followed by integer verification via numpy uint64 works for x >= 2;
    # for 3.13M elements, compute exact via Python map(math.isqrt) only on full array (takes ~1.8s).
    # Wait: for fast per-chunk verification, only compute for the chunk or cache full table!
    num_t = b2 << shift_t
    num_tol = b2 << shift_tol
    isqrt = math.isqrt
    mask64 = (1 << 64) - 1
    t_list = [((isqrt(num_t // int(xv)) + 1) >> 1) & mask64 for xv in x_arr]
    tol_list = [isqrt(num_tol // int(xv)) for xv in x_arr]
    target[:] = t_list
    tol[:] = tol_list
    return target, tol


def _invsqrt_validate_registers(circuit: km.Circuit, spec: ProblemSpecInvSqrt) -> tuple[list[int], list[int]]:
    regs = circuit.register_data
    names = list(regs.keys())
    if len(set(names)) != len(names) or names != ["x"]:
        raise ValueError(f"Invalid register schema: {names}; expected ['x']")
    x_reg = regs["x"]
    x_ids = []
    for item in x_reg:
        # kickmix returns km.q or km.b objects
        if not isinstance(item, km.q):
            raise ValueError(f"Register 'x' must contain only qubits, got {item!r}")
        x_ids.append(int(str(item)[1:]))
    if len(x_ids) != spec.width:
        raise ValueError(f"Expected {spec.width} x qubits, got {len(x_ids)}.")
    if len(set(x_ids)) != len(x_ids):
        raise ValueError("The x register must consist of distinct qubits.")
    x_set = set(x_ids)
    scratch = [i for i in range(circuit.num_qubits) if i not in x_set]
    return x_ids, scratch


def _values_to_bool_matrix(vals: np.ndarray, width: int) -> np.ndarray:
    """Convert shape-(batch,) integer array to shape-(width, batch) bool array."""
    shifts = np.arange(width, dtype=np.uint64)[:, None]
    return ((vals[None, :].astype(np.uint64) >> shifts) & np.uint64(1)).astype(np.bool_)


def _invsqrt_worker(args):
    kmb_path, start, stop, seed, spec, target_slice, tol_slice, x_ids, scratch = args
    circuit = km.Circuit.from_file(kmb_path)
    x_arr_reg = km.array([km.q(i) for i in x_ids])
    scratch_arr = km.array([km.q(i) for i in scratch]) if scratch else None
    sim = km.Simulator(batch_size=BATCH_SIZE, seed=seed, counting_operations=True)
    width = len(x_ids)

    s_idx = np.arange(start, stop, dtype=np.uint64)
    xs_all = (s_idx // np.uint64(spec.shots_per_x)) + np.uint64(1)
    min_x = int(xs_all[0])
    min_margin = 1 << 64
    worst_ratio = -1.0
    worst_x = 0
    mask64 = (1 << 64) - 1
    sign64 = 1 << 63

    for offset in range(0, len(xs_all), BATCH_SIZE):
        bx = xs_all[offset:offset + BATCH_SIZE]
        bits_in = _values_to_bool_matrix(bx, width)
        sim.clear_for_shot()
        sim.write_across_shots(x_arr_reg, bits_in)
        sim.do(circuit)
        bits_out = sim.read_across_shots(x_arr_reg)
        if not np.array_equal(bits_out, bits_in):
            return ("FAIL", "x was not restored.")
        if scratch_arr is not None:
            dirty_ints = sim.read_across_shots(scratch_arr, out=int)
            if any(dirty_ints):
                for qid, val in zip(scratch, dirty_ints):
                    if val:
                        return ("FAIL", f"Scratch qubit q{qid} did not return to |0>.")
        # Check phase error
        for i in range(BATCH_SIZE):
            xv = int(bx[i])
            theta = half_turns_to_units(sim.read_shot_phase(i))
            tgt = int(target_slice[xv - min_x])
            allowed = int(tol_slice[xv - min_x])
            diff = (theta - tgt) & mask64
            if diff >= sign64:
                diff -= 1 << 64
            used = abs(diff)
            if used > allowed:
                return (
                    "FAIL",
                    f"x={xv}: phase error {diff / 2**64:.3e} turns exceeds tolerance {allowed / 2**64:.3e}.",
                )
            margin = allowed - used
            if margin < min_margin:
                min_margin = margin
            ratio = used / allowed if allowed > 0 else float("inf")
            if ratio > worst_ratio or (ratio == worst_ratio and xv < worst_x):
                worst_ratio = ratio
                worst_x = xv

    st = sim.operation_statistics()
    zl = st.z_pow_clifford_hierarchy_counts
    t_base = int(zl.get(3, 0))
    n_rot = sum(int(v) for k, v in zl.items() if k >= 4)
    return ("OK", int(st.num_toffoli_like), t_base, n_rot, min_margin, worst_ratio, worst_x, len(xs_all))


def verify_invsqrt(
    kmb_path: str,
    spec: ProblemSpecInvSqrt | None = None,
    *,
    salt: str = "",
    seed: int | None = None,
    max_workers: int = 1,
    exact_single_shot: bool = False,
) -> dict[str, Any]:
    """Verify an invsqrt .kmb circuit.

    When exact_single_shot=True, tests every x in [1, max_x] with shots_per_x=1 (fast screening).
    Wait: for exact_single_shot=False with spec.shots_per_x=64, runs all 200,540,928 shots.
    """
    t0 = time.perf_counter()
    spec = spec or ProblemSpecInvSqrt.for_n_p(10)
    circuit = km.Circuit.from_file(kmb_path)
    x_ids, scratch = _invsqrt_validate_registers(circuit, spec)
    chash = circuit_sha256_bytes(kmb_path)
    base_seed = initial_seed(chash, salt) if seed is None else int(seed)

    if exact_single_shot:
        # Pad shots up to multiple of BATCH_SIZE by clamping last x to max_x.
        spx = 1
        eff_spec = ProblemSpecInvSqrt(
            n_p=spec.n_p, beta=spec.beta, precision_bits=spec.precision_bits,
            shots_per_x=spx, width=spec.width, max_x=spec.max_x,
        )
        total_real = eff_spec.max_x
        total_padded = ((total_real + BATCH_SIZE - 1) // BATCH_SIZE) * BATCH_SIZE
    else:
        eff_spec = spec
        total_real = eff_spec.num_shots
        total_padded = total_real

    # Full target & tol table
    all_x = np.arange(1, eff_spec.max_x + 1, dtype=np.uint64)
    target, tol = invsqrt_reference_values(eff_spec, all_x)

    # Note: for speed when shots_per_x=1, handle padding cleanly inside worker via custom loop below
    if total_padded != total_real:
        # Fast direct single-process or multi-process sweep over [1, max_x]
        res = _verify_invsqrt_domain(kmb_path, eff_spec, base_seed, target, tol, x_ids, scratch, max_workers)
    else:
        chunk_shots = INVSQRT_BATCHES_PER_CHUNK * BATCH_SIZE
        starts = list(range(0, total_real, chunk_shots))
        seeds = np.random.SeedSequence(base_seed, pool_size=8).generate_state(
            4 * len(starts), dtype=np.uint64
        ).reshape(-1, 4)
        tasks = []
        for i, s in enumerate(starts):
            e = min(s + chunk_shots, total_real)
            x_lo = (s // eff_spec.shots_per_x) + 1
            x_hi = ((e - 1) // eff_spec.shots_per_x) + 1
            c_seed = int.from_bytes(seeds[i], "little")
            tasks.append((
                kmb_path, s, e, c_seed, eff_spec,
                target[x_lo - 1:x_hi], tol[x_lo - 1:x_hi], x_ids, scratch
            ))
        if max_workers <= 1:
            results = [_invsqrt_worker(t) for t in tasks]
        else:
            with mp.get_context("fork").Pool(max_workers) as pool:
                results = pool.map(_invsqrt_worker, tasks)
        tof = t_base = n_rot = n_shots = 0
        min_margin = 1 << 64
        worst = (-1.0, 0)
        for r in results:
            if r[0] == "FAIL":
                raise AssertionError(r[1])
            _, rt, rb, rn, rm, wr, wx, ns = r
            tof += rt
            t_base += rb
            n_rot += rn
            n_shots += ns
            min_margin = min(min_margin, rm)
            worst = max(worst, (wr, -wx))
        res = (tof, t_base, n_rot, min_margin, worst[0], -worst[1], n_shots)

    tof, t_base, n_rot, min_margin, worst_ratio, worst_x, n_shots = res
    toffoli_count = tof / n_shots
    t_mean = t_base / n_shots
    n_rot_mean = n_rot / n_shots
    eps = math.pi * min_margin / (2**64) / n_rot_mean if n_rot_mean else None
    if n_rot_mean and not (eps > 0.0):
        raise AssertionError("No tolerance left for rotation synthesis error.")
    t_total = t_mean + (n_rot_mean * rotation_t_count(eps) if n_rot_mean else 0.0)
    toff_eq = toffoli_count + t_total / T_PER_TOFFOLI
    st_static = circuit.operation_statistics()
    return {
        "status": "PASS",
        "score": circuit.num_qubits * toff_eq,
        "toffoli_equivalent": toff_eq,
        "toffoli_count": toffoli_count,
        "max_toffoli_count": int(st_static.num_toffoli_like),
        "t_count": t_mean,
        "rotation_count": n_rot_mean,
        "rotation_eps": eps,
        "num_qubits": circuit.num_qubits,
        "reaction_depth": int(circuit.reaction_depth()),
        "num_ops": len(circuit),
        "verified_shots": n_shots,
        "worst_error_over_tolerance": worst_ratio,
        "worst_x": worst_x,
        "circuit_sha256": chash,
        "seconds": time.perf_counter() - t0,
    }


def _verify_invsqrt_domain_worker(args):
    kmb_path, x_lo, x_hi, seed, shots_per_x, target_slice, tol_slice, x_ids, scratch = args
    circuit = km.Circuit.from_file(kmb_path)
    x_arr_reg = km.array([km.q(i) for i in x_ids])
    scratch_arr = km.array([km.q(i) for i in scratch]) if scratch else None
    width = len(x_ids)
    sim = km.Simulator(batch_size=BATCH_SIZE, seed=seed, counting_operations=True)
    xs_all = np.repeat(np.arange(x_lo, x_hi + 1, dtype=np.uint64), shots_per_x)
    real_len = len(xs_all)
    pad = (-real_len) % BATCH_SIZE
    if pad:
        xs_padded = np.concatenate([xs_all, np.full(pad, x_hi, dtype=np.uint64)])
    else:
        xs_padded = xs_all

    min_margin = 1 << 64
    worst_ratio = -1.0
    worst_x = 0
    mask64 = (1 << 64) - 1
    sign64 = 1 << 63
    for offset in range(0, len(xs_padded), BATCH_SIZE):
        bx = xs_padded[offset:offset + BATCH_SIZE]
        bits_in = _values_to_bool_matrix(bx, width)
        sim.clear_for_shot()
        sim.write_across_shots(x_arr_reg, bits_in)
        sim.do(circuit)
        bits_out = sim.read_across_shots(x_arr_reg)
        if not np.array_equal(bits_out, bits_in):
            return ("FAIL", "x was not restored.")
        if scratch_arr is not None:
            dirty_ints = sim.read_across_shots(scratch_arr, out=int)
            if any(dirty_ints):
                for qid, val in zip(scratch, dirty_ints):
                    if val:
                        return ("FAIL", f"Scratch qubit q{qid} did not return to |0>.")
        limit = min(BATCH_SIZE, real_len - offset)
        for i in range(limit):
            xv = int(bx[i])
            theta = half_turns_to_units(sim.read_shot_phase(i))
            tgt = int(target_slice[xv - x_lo])
            allowed = int(tol_slice[xv - x_lo])
            diff = (theta - tgt) & mask64
            if diff >= sign64:
                diff -= 1 << 64
            used = abs(diff)
            if used > allowed:
                return ("FAIL", f"x={xv}: phase error {diff/2**64:.3e} > tol {allowed/2**64:.3e}")
            margin = allowed - used
            if margin < min_margin:
                min_margin = margin
            ratio = used / allowed if allowed > 0 else float("inf")
            if ratio > worst_ratio or (ratio == worst_ratio and xv < worst_x):
                worst_ratio = ratio
                worst_x = xv

    st = sim.operation_statistics()
    zl = st.z_pow_clifford_hierarchy_counts
    return (
        "OK",
        int(st.num_toffoli_like),
        int(zl.get(3, 0)),
        sum(int(v) for k, v in zl.items() if k >= 4),
        min_margin,
        worst_ratio,
        worst_x,
        len(xs_padded),
    )


def _verify_invsqrt_domain(kmb_path, spec, base_seed, target, tol, x_ids, scratch, max_workers):
    chunk_x = max(1, (spec.max_x + max_workers - 1) // max(1, max_workers))
    ranges = [(lo, min(lo + chunk_x - 1, spec.max_x)) for lo in range(1, spec.max_x + 1, chunk_x)]
    seeds = np.random.SeedSequence(base_seed, pool_size=8).generate_state(
        4 * len(ranges), dtype=np.uint64
    ).reshape(-1, 4)
    tasks = [
        (kmb_path, lo, hi, int.from_bytes(seeds[i], "little"), spec.shots_per_x,
         target[lo - 1:hi], tol[lo - 1:hi], x_ids, scratch)
        for i, (lo, hi) in enumerate(ranges)
    ]
    if max_workers <= 1:
        results = [_verify_invsqrt_domain_worker(t) for t in tasks]
    else:
        with mp.get_context("fork").Pool(max_workers) as pool:
            results = pool.map(_verify_invsqrt_domain_worker, tasks)
    tof = t_base = n_rot = n_shots = 0
    min_margin = 1 << 64
    worst = (-1.0, 0)
    for r in results:
        if r[0] == "FAIL":
            raise AssertionError(r[1])
        _, rt, rb, rn, rm, wr, wx, ns = r
        tof += rt
        t_base += rb
        n_rot += rn
        n_shots += ns
        min_margin = min(min_margin, rm)
        worst = max(worst, (wr, -wx))
    return (tof, t_base, n_rot, min_margin, worst[0], -worst[1], n_shots)


# ---------------------------------------------------------------------------
# Benchmark II: dqi
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProblemSpecDQI:
    m: int = 4095
    n: int = 70
    degree: int = 12
    r: int = 2016
    num_shots: int = 102400

    @property
    def max_errors(self) -> int:
        return self.n // 2

    @classmethod
    def benchmark_instance(cls, **kw) -> "ProblemSpecDQI":
        return cls(**kw)


class FieldTables:
    """Fast GF(2^d) exp/log lookup tables matching kickmix.GF2Field."""

    def __init__(self, field: km.GF2Field):
        self.field = field
        self.degree = field.degree
        q = 1 << field.degree
        self.order = q - 1
        prim = field.primitive_element
        antilog = np.empty(2 * self.order, dtype=np.int32)
        log = np.full(q, -1, dtype=np.int32)
        cur = 1
        for i in range(self.order):
            antilog[i] = cur
            antilog[i + self.order] = cur
            log[cur] = i
            cur = field.mul(cur, prim)
        self.antilog = antilog
        self.log = log


def optimal_dqi_weights(m: int, ell: int, degree: int, r: int) -> np.ndarray:
    """Principal eigenvector of the DQI tridiagonal matrix (Eq. 22 / Lemma 9.2)."""
    q = 1 << degree
    diag = np.arange(ell + 1, dtype=np.float64) * (q - 2 * r) / math.sqrt(r * (q - r))
    idx = np.arange(1, ell + 1, dtype=np.float64)
    off = np.sqrt(idx * (m - idx + 1))
    mat = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    eigvals, eigvecs = np.linalg.eigh(mat)
    v = eigvecs[:, -1]
    if v[np.argmax(np.abs(v))] < 0:
        v = -v
    return v / np.linalg.norm(v)


def clopper_pearson_upper_bound(k: int, n: int, log2_delta: float = DEFAULT_LOG2_DELTA) -> float:
    """One-sided Clopper-Pearson upper bound p+ such that P(Bin(n, p+) <= k) = 2^(log2_delta)."""
    if k >= n:
        return 1.0
    log_delta = log2_delta * math.log(2.0)
    if k == 0:
        return -math.expm1(log_delta / n)
    # Solve stats.binom.logcdf(k, n, p) == log_delta
    def f(p: float) -> float:
        return float(stats.binom.logcdf(k, n, p)) - log_delta

    lo = max(k / n, 1e-15)
    hi = 1.0 - 1e-15
    if f(hi) >= 0:
        return 1.0
    return float(optimize.brentq(f, lo, hi, xtol=1e-14, rtol=1e-13))


def repetition_overhead(eps: float) -> float:
    """R(eps) = ln(2) / (-ln(0.5 + 2*sqrt(eps))) for eps < 1/16."""
    if eps >= 1.0 / 16.0:
        return float("inf")
    return math.log(2.0) / (-math.log(0.5 + 2.0 * math.sqrt(eps)))


def _dqi_validate_registers(circuit: km.Circuit, spec: ProblemSpecDQI):
    regs = dict(circuit.register_data)
    s_names = [f"S{i}" for i in range(spec.n)]
    e_names = [f"E{j}" for j in range(spec.m)]
    if set(regs.keys()) != set(s_names) | set(e_names):
        raise ValueError(f"Registers must be exactly S0..S{spec.n-1} and E0..E{spec.m-1}.")
    syn_ids = []
    for name in s_names:
        arr = regs[name]
        if len(arr) != spec.degree or not all(isinstance(x, km.q) for x in arr):
            raise ValueError(f"Register {name!r} must be {spec.degree} qubits.")
        syn_ids.extend(int(str(x)[1:]) for x in arr)
    if len(set(syn_ids)) != len(syn_ids):
        raise ValueError("Syndrome registers must not overlap.")
    e_ids = []
    for name in e_names:
        arr = regs[name]
        if len(arr) != spec.degree or not all(isinstance(x, km.b) for x in arr):
            raise ValueError(f"Register {name!r} must be {spec.degree} classical bits.")
        e_ids.extend(int(str(x)[1:]) for x in arr)
    if len(set(e_ids)) != len(e_ids):
        raise ValueError("MBUC bit registers must not overlap.")
    syn_set = set(syn_ids)
    scratch_ids = [i for i in range(circuit.num_qubits) if i not in syn_set]
    return syn_ids, e_ids, scratch_ids


def _sample_dqi_batch(spec: ProblemSpecDQI, tables: FieldTables, rng: np.random.Generator, batch_size: int, wp: np.ndarray):
    weights = rng.choice(len(wp), size=batch_size, p=wp)
    order = tables.order
    antilog = tables.antilog
    syndromes = np.zeros((batch_size, spec.n), dtype=np.int32)
    mbuc = rng.integers(0, 1 << spec.degree, size=(batch_size, spec.m), dtype=np.int32)
    phases = np.zeros(batch_size, dtype=bool)
    i_mult = np.arange(1, spec.n + 1, dtype=np.int64)
    for shot in range(batch_size):
        w = int(weights[shot])
        if w == 0:
            continue
        pos = rng.choice(spec.m, size=w, replace=False)
        vals = rng.integers(1, 1 << spec.degree, size=w, dtype=np.int32)
        parity = 0
        for p, v in zip(pos, vals):
            pi = int(p)
            vi = int(v)
            parity ^= (vi & int(mbuc[shot, pi])).bit_count() & 1
            lv = int(tables.log[vi])
            exps = (lv + i_mult * pi) % order
            # XOR across error symbols
            for si in range(spec.n):
                syndromes[shot, si] ^= int(antilog[exps[si]])
        phases[shot] = bool(parity)
    return syndromes, mbuc, phases


def _dqi_worker(args):
    kmb_path, tasks, spec, syn_ids, e_ids, scratch_ids, wp = args
    circuit = km.Circuit.from_file(kmb_path)
    field = km.GF2Field(spec.degree)
    tables = FieldTables(field)
    s_regs = [km.array([km.q(syn_ids[i * spec.degree + k]) for k in range(spec.degree)]) for i in range(spec.n)]
    e_regs = [km.array([km.b(e_ids[j * spec.degree + k]) for k in range(spec.degree)]) for j in range(spec.m)]
    val_errors = 0
    phase_errors = 0
    toffolis = 0
    for sample_seed, sim_seed in tasks:
        rng = np.random.default_rng(sample_seed)
        syndromes, mbuc, expected_phases = _sample_dqi_batch(spec, tables, rng, BATCH_SIZE, wp)
        sim = km.Simulator(batch_size=BATCH_SIZE, seed=sim_seed, counting_operations=True)
        for i in range(spec.n):
            sim.write_across_shots(s_regs[i], _values_to_bool_matrix(syndromes[:, i], spec.degree))
        for j in range(spec.m):
            sim.write_across_shots(e_regs[j], _values_to_bool_matrix(mbuc[:, j], spec.degree))
        sim.do(circuit)
        bad = np.zeros(BATCH_SIZE, dtype=bool)
        for i in range(spec.n):
            bits_exp = _values_to_bool_matrix(syndromes[:, i], spec.degree)
            bits_out = sim.read_across_shots(s_regs[i])
            bad |= np.any(bits_out != bits_exp, axis=0)
        if scratch_ids:
            scratch_arr = km.array([km.q(q) for q in scratch_ids])
            dirty_ints = sim.read_across_shots(scratch_arr, out=int)
            if any(dirty_ints):
                dirty_mask = 0
                for v in dirty_ints:
                    dirty_mask |= v
                for sh in range(BATCH_SIZE):
                    if (dirty_mask >> sh) & 1:
                        bad[sh] = True
        v_err = int(bad.sum())
        pf = np.asarray(sim.read_phase_flipped_across_shots(), dtype=bool)
        p_err = int(((pf ^ expected_phases) & ~bad).sum())
        val_errors += v_err
        phase_errors += p_err
        toffolis += int(sim.operation_statistics().num_toffoli_like)
    return val_errors, phase_errors, toffolis


def verify_dqi(
    kmb_path: str,
    spec: ProblemSpecDQI | None = None,
    *,
    salt: str = "",
    seed: int | None = None,
    max_workers: int = 1,
    log2_delta: float = DEFAULT_LOG2_DELTA,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    spec = spec or ProblemSpecDQI.benchmark_instance()
    assert spec.num_shots % BATCH_SIZE == 0
    circuit = km.Circuit.from_file(kmb_path)
    st_static = circuit.operation_statistics()
    if st_static.num_z_pow():
        raise ValueError("Z_POW gates are not allowed in Benchmark II.")
    syn_ids, e_ids, scratch_ids = _dqi_validate_registers(circuit, spec)
    chash = circuit_sha256_bytes(kmb_path)
    base_seed = initial_seed(chash, salt) if seed is None else int(seed)
    n_batches = spec.num_shots // BATCH_SIZE
    seeds = np.random.SeedSequence(base_seed, pool_size=8).generate_state(
        8 * n_batches, dtype=np.uint64
    ).reshape(-1, 2, 4)
    all_tasks = [
        (int.from_bytes(seeds[i, 0], "little"), int.from_bytes(seeds[i, 1], "little"))
        for i in range(n_batches)
    ]
    wp = optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    wp = wp / wp.sum()
    if max_workers <= 1 or n_batches == 1:
        val_errors, phase_errors, tof = _dqi_worker((kmb_path, all_tasks, spec, syn_ids, e_ids, scratch_ids, wp))
    else:
        chunks = [all_tasks[i::max_workers] for i in range(max_workers) if all_tasks[i::max_workers]]
        with mp.get_context("fork").Pool(len(chunks)) as pool:
            res = pool.map(
                _dqi_worker,
                [(kmb_path, ch, spec, syn_ids, e_ids, scratch_ids, wp) for ch in chunks],
            )
        val_errors = sum(r[0] for r in res)
        phase_errors = sum(r[1] for r in res)
        tof = sum(r[2] for r in res)

    total_errors = val_errors + phase_errors
    eps_plus = clopper_pearson_upper_bound(total_errors, spec.num_shots, log2_delta=log2_delta)
    if eps_plus >= 1.0 / 16.0:
        raise AssertionError(
            f"Effective error rate {eps_plus:.4f} >= 1/16 (value={val_errors}, phase={phase_errors}/{spec.num_shots})"
        )
    rep = repetition_overhead(eps_plus)
    mean_tof = tof / spec.num_shots
    nq = circuit.num_qubits
    return {
        "status": "PASS",
        "score": rep * (nq ** 2) * mean_tof,
        "repetition_overhead": rep,
        "eps_hat": total_errors / spec.num_shots,
        "eps_plus": eps_plus,
        "value_errors": val_errors,
        "phase_errors": phase_errors,
        "toffoli_count": mean_tof,
        "max_toffoli_count": int(st_static.num_toffoli_like),
        "num_qubits": nq,
        "reaction_depth": int(circuit.reaction_depth()),
        "num_ops": len(circuit),
        "verified_shots": spec.num_shots,
        "circuit_sha256": chash,
        "seconds": time.perf_counter() - t0,
    }
