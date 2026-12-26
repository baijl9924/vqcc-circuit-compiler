# vqcc-circuit-compiler

Apache-2.0 reversible quantum circuit compilers targeting two mathematically specified benchmarks in Google Quantum AI's Verifiable Quantum Circuit Compilation (VQCC) challenge on Kaggle (`161954`, spec paper `arXiv:2610.22367` / `arXiv:2610.23832`): Benchmark I (`invsqrt`, fixed-point phase kickback of `1/sqrt(x)`) and Benchmark II (`dqi`, reversible Reed-Solomon `RS(4095, 4025)` syndrome decoding over `GF(2^12)`).

All circuits are built with PyPI `kickmix==1.0.0` and verified locally against `src/verifiers.py`, which implements the exact specification from `arXiv:2610.23832`. Before uploading to Kaggle, re-verify the generated `.kmb` files against Kaggle's official `verifiers/invsqrt/verify_submission_invsqrt.py` and `verifiers/dqi/verify_submission_dqi.py` scripts at full shot counts (200,540,928 shots for `invsqrt` and 102,400 shots for `dqi`).

## Results Summary

### Benchmark I (`invsqrt`, `n_p=10`, `beta=1`, `width=22`, `max_x=3,133,452`)

Score metric: `S = Q * (Toffolis + (T_base + n_rot * (0.56 * log2(1 / eps) + 5.3)) / 4)`. Lower is better.

| Version | Qubits (`Q`) | Toffolis | `Teq` | Score (`S`) | `worst err/tol` | Speedup vs paper ref | Speedup vs local ref |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paper baseline (`arXiv:2610.23832`) | 260 | 7,735 | 7,988.0 | 2,076,774.2 | n/a | 1.00x | n/a |
| Local baseline (`invsqrt_baseline_np10.kmb`) | 259 | 8,781 | 9,033.6 | 2,339,700.6 | 0.477 | 0.89x | 1.00x |
| `v4_m7_g4_merged_cu` | 107 | 4,438 | 4,681.7 | 500,941.5 | 0.948 | 4.15x | 4.67x |
| `v7_m7_sep_g0_1_d1_1` | 86 | 4,902 | 5,523.3 | 475,001.9 | 0.909 | 4.37x | 4.93x |
| `v8_d2_m7_ch17_cu` | 86 | 4,576 | 5,197.3 | 446,965.9 | 0.909 | 4.65x | 5.23x |
| `v9_m7_sep_gc` | 81 | 4,038 | 4,659.3 | 377,401.5 | 0.909 | 5.50x | 6.20x |
| `v10_m7_hyb_gc_ga` | 82 | 3,774 | 4,395.3 | 360,412.7 | 0.909 | 5.76x | 6.49x |
| `v11_m7_02_gc_ga` | 82 | 2,962 | 3,583.3 | 293,828.7 | 0.909 | 7.07x | 7.96x |
| `final_m8_lowq_gc_ga` | 79 | 3,191 | 3,787.7 | 299,225.6 | 0.839 | 6.94x | 7.82x |
| `final_m7_lowq_gc_ga` (best) | 82 | 2,884 | 3,505.3 | 287,432.7 | 0.909 | 7.23x | 8.14x |

`invsqrt_final_m7_lowq_gc_ga.kmb` (`T=1`, `Z_POW=88`, `n_rot=86`) passed exact single-shot verification across all 3,133,452 domain inputs (`worst err/tol = 0.909`, zero `x` restoration errors, zero dirty scratch qubits) and 4,194,304 HMR-randomized shots (65,536 stratified inputs covering `1..2048`, worst-case boundaries, and uniform samples, 64 shots each, `bad_x=0`, `dirty_q=0`, `fails=0`, `worst_err/tol=0.9085`).

For context against the public Apache-2.0 frontier documented in `kickmix-engine`: `07314803a092` achieves `102,664.24` (20.23x) and `bce2948ff24e` achieves `100,568.50` (20.65x).

### Benchmark II (`dqi`, `RS(4095, 4025)` over `GF(2^12)`, `m=4095`, `n=70`, `ell=35`, `r=2016`)

Score metric: `S = R(eps+) * Q^2 * T`, where `eps+` is the one-sided Clopper-Pearson upper bound at `delta = 2^-128` and `R(eps) = ln(2) / (-ln(0.5 + 2 * sqrt(eps)))`. Lower is better. Circuits with `eps+ >= 1/16` are rejected.

| Version | Qubits (`Q`) | Toffolis (`T`) | Verification shots | `val_err` | `ph_err` | `S` (at observed `N` or extrapolated `102,400`) | Speedup vs paper ref |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Paper baseline (`arXiv:2610.23832`) | 1,893 | 5,725,461 | 102,400 | 0 | 0 | `2.4441e+13` (`R=1.19126`) | 1.00x |
| `dqi_full_m1_d1` | 1,929 | 885,280 | 1,024 | 0 | 2 | `3.9242e+12` (if `k=0`) | 6.23x (at `k=0`) |
| `dqi_v2_m1_d1` | 1,898 | 741,498 | 4,096 | 1 | 8 | `3.1821e+12` (if `k=0`) | 7.68x (at `k=0`) |
| `dqi_v3_m1_d1` | 1,917 | 882,916 | 8,192 | 2 | 0 | `3.8652e+12` (if `k=0`) | 6.32x (at `k=0`) |
| `dqi_v4_m1_d1_tau37` | 1,929 | 860,812 | 8,192 | 2 | 0 | `3.8157e+12` (if `k=0`) | 6.41x (at `k=0`) |
| `dqi_v5_m1_d2_tau37` (best) | 1,954 | 874,405 | 16,384 | 3 | 1 | `5.5537e+12` (measured `N=16,384`, `R=1.66348`); `4.2265e+12` (extrapolated `k=25/102,400`, `R=1.26595`) | 4.40x measured / 5.78x extrapolated (6.15x at `k=0`) |

`dqi_v5_m1_d2_tau37.kmb` (`74,739,239` ops, `1.12 GB`, not committed due to GitHub's 100 MB file limit) achieved a `4 / 16,384 = 0.0244%` total failure rate across 16,384 draws from the exact principal-eigenvector DQI weight distribution (`E[w]=31.05`, `P(w=35)=2.77%`).

For context against the public Apache-2.0 frontier documented in `kickmix-engine`: `4ee7a17b4cbc` achieves `Q=889, S=4.1478e+11` (58.9x) and `e3928244a1c1` achieves `S=3.7737e+11` (64.8x).

## Key Optimizations

For `invsqrt`:
- Exact 1-bit binary normalization into `[1, 2)` covering 100% of `x in [1, 3,133,452]` with zero-overlap LSB reuse during `Z_POW` phasing.
- Phase-factored evaluation splitting `exp(2*pi*i * 2^(s-10) * (t0 - p1 + p2))` into three independent phase kickbacks so `t0` (26 qubits) never coexists with `c1`, `p1`, `c2`, or `q2`.
- Zero-tail LSB-to-MSB shift-add multiplication and squaring tracking exact running upper bounds (`rmax`) so `b.iadd` never ripples past active bits (`0.83 T/bit` instead of `9.33 T/bit` on narrow rows), with the `j=0` partial product emitted as pure `init_and` / `del_and`.
- Lifetime-extended merged QROM (`init_lookup(t0, c2)` followed by `del_lookup(t0)`, keeping `c2` and `q2` alive across `phase_overlap(p2)`, and keeping `c1` alive across `phase_overlap(p1)`), cutting `m=7` QROM calls from 5 down to 2 with zero peak-qubit increase.
- Precomputed `u_ge[0..9] = (s >= k+1)` via 2-bit low decode and 3 scratch qubits (`_compute_u_ge_lowq`), replacing 60 `flip_if_less_than` calls with 3 lightweight XOR passes without raising peak qubit count.
- Exact per-interval integer residual centering on `t0`.

For `dqi`:
- Pure-CNOT isomorphism between Google's `GF(2^12) = F_2[a]/(a^12 + a^6 + a^4 + a + 1)` (`0x1053`), composite tower `GF(((2^3)^2)^2)` (54-AND mul, 75-Toffoli inversion with 18 scaffold qubits vs `kickmix`'s 315T and 60 ancillas), and `GF((2^3)^4)` using 7-point Toom-Cook-4 over `GF(2^3)` (42-AND bilinear mul using 1 ancilla and 0 reverse Toffolis, vs 63T and 12 ancillas in `kickmix`).
- Rescaled Berlekamp-Massey with `sigma_0 * delta = 1` invariant, conditional routing (`CSWAP` + single shared multiply-add), adaptive prefix lengths `k_r = min(35, (r + 1) // 2 + 1)`, cyclic `tau` of length 37 (`ell + 2`), and exact dagger `D=2` retain stack tracked by `full[0..1]`.
- In-place evaluator transform mapping `S[0..34] -> omega[0..34]` and `S[35..69] -> 0`, freeing 420 clean qubits inside the syndrome register itself.
- Parked-quotient half-degree extended Euclidean algorithm on `(E, O)` where `sigma = E^2 + z * O^2`, back-substituting `(A, B)` into `S[35..68]` (reclaiming `ab_spare` and reusing `S[69]` as temporary `g_inv` / `ev_a`), plus exact degree-2 fused jump repair (`jmp[1..16]`) using `r1[mm] == 0` to park `q0` with zero extra polynomial registers and `CSWAP(jmp[mm], r0[mm], r0[mm+1])` inside back-substitution.
- Phase-only Chien scan over all 4,095 positions with pure-CNOT coefficient stepping, 11-Toffoli zero test, and 12-Toffoli trace-dual Forney phase (23 Toffolis/position).

## Benchmark III (`dfthcsos`)

`dfthcsos` requires the gated 128 MB FeMoCo `FCIDUMP` and official `verifiers/` package from Kaggle dataset `google-verifiable-quantum-circuit-compilation`. Once downloaded locally after Kaggle login, `dfthcsos` can be verified with the official scripts alongside `invsqrt` and `dqi`.

## Reproducing & Testing

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run unit and integration tests (GF(2^12) 54T/42T mul & inv, 12T Forney phase,
# end-to-end DQI v5 on (15,6,3) and (63,14,7), invsqrt edge/sample verification)
PYTHONPATH=src python -m unittest discover -s tests -v

# Regenerate and verify winning invsqrt circuits (3,133,452 inputs each)
PYTHONPATH=src python -u src/invsqrt_final.py

# Regenerate and verify full RS(4095, 4025) dqi_v5 circuit (~117s build, 1.12 GB)
PYTHONPATH=src python -u src/dqi_v5.py
```

## Artifacts & SHA-256

Verified `invsqrt` and `dqi` `.kmb` binaries are kept locally (excluded via `.gitignore`) and reproduced deterministically by the scripts above:
- `artifacts/invsqrt_baseline_np10.kmb`: `108a2af98c35f87fe9129b1c4aa938c8e72e1a5c620e5f1ed3bf9d019ca5cd96` (735 KB)
- `artifacts/invsqrt_final_m7_lowq_gc_ga.kmb`: `be648fc3ca3901bfa3beb4b32ec70b70a7dd334d0137e1ba93448bc9d966bbef` (433 KB)
- `artifacts/invsqrt_final_m8_lowq_gc_ga.kmb`: `8c454127981a57b8c54a89b06713c7408561fcd9cbf36588ac3e8f00759adea8` (705 KB)
- `artifacts/dqi_v5_m1_d2_tau37.kmb`: `6d24f5ae33697c3db1d8c880decbd273da5d137f866b793d36b8a2586131fafd` (1.12 GB)

## Competition Eligibility & Rules Note

Mainland China is not on Kaggle's comprehensive U.S. embargo list, so solo participation on the leaderboard is generally permitted. Cash prize payout and institutional eligibility may still be affected by U.S. export-control lists, Google policies, or local regulations. Check the official Kaggle competition rules directly before submitting for prizes.

## License

Apache-2.0. See `LICENSE`.
