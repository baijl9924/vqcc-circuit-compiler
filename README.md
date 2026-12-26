# vqcc-circuit-compiler

Apache-2.0 reversible quantum circuit compilers targeting two mathematically specified benchmarks in Google Quantum AI's Verifiable Quantum Circuit Compilation (VQCC) challenge on Kaggle (`161954`, spec paper `arXiv:2610.22367` / `arXiv:2610.23832`): Benchmark I (`invsqrt`, fixed-point phase kickback of `1/sqrt(x)`) and Benchmark II (`dqi`, reversible Reed-Solomon `RS(4095, 4025)` syndrome decoding over `GF(2^12)`).

All circuits are built with PyPI `kickmix==1.0.0` and verified locally against `src/verifiers.py`, which mirrors the specification from `arXiv:2610.23832`. Before uploading to Kaggle, re-verify the generated `.kmb` files against Kaggle's official `verifiers/invsqrt/verify_submission_invsqrt.py` and `verifiers/dqi/verify_submission_dqi.py` scripts at full shot counts (200,540,928 shots for `invsqrt` and 102,400 shots for `dqi`).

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
| `final_m7_lowq_gc_ga` (v1 best) | 82 | 2,884 | 3,505.3 | 287,432.7 | 0.909 | 7.23x | 8.14x |
| `v15_m7_1ph_m012_gc` (lowest Toffoli) | 129 | 2,052 | 2,302.9 | 297,070.1 | n/a | 6.99x | 7.88x |
| `v17_m7_sep_nouge` | 82 | 2,842 | 3,463.3 | 283,988.7 | 0.909 | 7.31x | 8.24x |
| `v19_m7_q74` | 72 | 3,262 | 3,883.3 | 279,596.0 | 0.909 | 7.43x | 8.37x |
| `v20_sep_x21_q74` (v2 best) | 72 | 3,198 | 3,819.3 | 274,988.0 | 0.909 | 7.55x | 8.51x |

`invsqrt_v20_sep_x21_q74.kmb` (`T=1`, `Z_POW=88`, `n_rot=86`, `eps=2.0980e-13`, `reaction_depth=1,299`, `ops=30,248`) passed exact single-shot verification across all 3,133,452 domain inputs (`3,134,464` padded shots, `worst err/tol = 0.9085`, `worst_x = 901183`, zero restoration errors, zero dirty scratch qubits) and 4,194,304 HMR-randomized shots (65,536 stratified inputs covering `1..2048`, worst-case boundaries, and uniform samples, 64 shots each, `bad_x=0`, `dirty_q=0`, `fails=0`, `worst_err/tol=0.9085`).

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
| `dqi_v5_m1_d2_tau37` (v1 best) | 1,954 | 874,405 | 16,384 | 3 | 1 | `5.5537e+12` (measured `N=16,384`, `R=1.66348`); `4.2265e+12` (extrapolated `k=25/102,400`, `R=1.26595`) | 4.40x meas / 5.78x ext (6.15x at `k=0`) |
| `dqi_v6_hybrid_zeroab` | 1,941 | 841,790 | 4,096 | 0 | 0 | `9.4660e+12` (measured `N=4,096`, `R=2.9848`); `3.7780e+12` (if `k=0`) | 2.58x meas / 6.47x at `k=0` |
| `dqi_v7_full` (v2 best) | 1,886 | 768,594 | 16,384 | 0 | 1 | `4.4098e+12` (measured `N=16,384`, `R=1.61300`); `3.3259e+12` (extrapolated `k=6/102,400`, `R=1.21656`) | 5.54x meas / 7.35x ext (7.50x at `k=0`) |

`dqi_v7_full.kmb` (`96,114,537` ops, `1,490.8 MB` uncompressed, `177 MB` gzipped locally, excluded from git) achieved a `1 / 16,384 = 0.0061%` total failure rate across 16,384 draws from the exact principal-eigenvector DQI weight distribution (`E[w]=31.05`, `P(w=35)=2.77%`), using 7 fewer qubits than Google's paper baseline (`1,886` vs `1,893`) and 105,811 fewer Toffolis than `dqi_v5`.

For context against the public Apache-2.0 frontier documented in `kickmix-engine`: `4ee7a17b4cbc` achieves `Q=889, S=4.1478e+11` (58.9x) and `e3928244a1c1` achieves `S=3.7737e+11` (64.8x).

## Key Optimizations

For `invsqrt` (v2 upgrades on top of v1):
- Replaced the 16-qubit `u_ge[0..9]` precompute register (`28T`) in `phase_overlap` with inline `_apply_s_ge_phase` (`4` transient qubits, ~13T, 0T reverse via `del_and`), cutting `m7_sep_nouge` to `2,842T` (`7.31x`).
- Added hybrid Q-capped LSB-to-MSB multiplication and squaring (`src/invsqrt_v19.py`), using Gidney out-of-place `init_and` plus `b.iadd` (`2T/bit`) whenever live qubits fit under `q_cap` and switching to a 1-ancilla controlled Cuccaro-Gidney adder (`src/invsqrt_v16.py`, `3T/bit`, 1 clean ancilla) only on the widest rows that would otherwise spike peak qubit count.
- Reclaimed guaranteed-`|1>` `x[21]` after `normalize_1bit` (`b.x(x[21])` before and after) as the free clean ancilla `c0_anc` (`src/invsqrt_v20.py`), lowering peak qubits to `72` at `3,198T` (`274,988.0`, `7.55x`).

For `dqi` (v2 upgrades on top of v1):
- Built a 66-Toffoli hybrid `GF(2^12)` inversion (`src/gf2_12_hybrid.py`) mapping a 15-AND Toom-Cook-3 `GF(2^6) = GF((2^2)^3)` multiplier directly into tower `GF((2^3)^2)` coordinates (`15 + 21 + 30 = 66T` forward, `18` scaffold qubits, down from `75T` in `dqi_v5`).
- Replaced half-degree EEA, park/unpark, and Chien evaluation (`361kT` plus `36` flag qubits) with a 72-Toffoli zero-AB Forney phase emitter (`emit_zero_ab_forney_phase_tower`, 0T uncompute via `del_and`) plus a kept 10-qubit zero-test AND-tree (`83T/position` total).
- Truncated in-place omega computation to `S[0..ell-1]` only (`S[ell..n-1]` is never read without half-EEA), eliminating `2,450` `GF(2^12)` multiplies (`-102,900` Toffolis, `-12.2%`), and avoided normalizing `sig[1..ell]` by scaling `S[0..ell-1]` in-place by `sig[0]` (eliminating `sig0_save`, `-12` qubits).
- Reused `sig[0]`, `sig[1]`, and `om[0]` in-place via pure-CNOT XOR/restore for `ev_sig`, `ev_den`, and `ev_om` (`-24` qubits, `0` extra Toffolis).
- Compressed `rep_flags[0..69]` (`70` qubits) into a strictly-increasing gap-run tracker (`d_zero=4`, `max_flush=1`, `0/50,000` empirical overflows across 50k DQI shots, cutting peak qubits from `1,941` in `dqi_v6` to `1,886` in `dqi_v7`).

## Benchmark III (`dfthcsos`)

`dfthcsos` requires the gated 128 MB FeMoCo `FCIDUMP` and official `verifiers/` package from Kaggle dataset `google-verifiable-quantum-circuit-compilation`. Neither file is present locally, so `dfthcsos` has not been built or verified here.

## Reproducing & Testing

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run unit and integration tests (GF(2^12) 54T/42T/66T mul & inv, 12T and 72T Forney phase,
# end-to-end DQI v5/v6/v7 on (15,6,3) and (63,14,7), invsqrt final & v20 edge/sample checks)
PYTHONPATH=src python -m unittest discover -s tests -v

# Regenerate and verify winning invsqrt v20 circuit (3,133,452 inputs)
PYTHONPATH=src python -u src/invsqrt_v20.py

# Regenerate and verify full RS(4095, 4025) dqi_v7 circuit (~93s build, ~1.49 GB, 16,384 shots)
PYTHONPATH=src python -u src/dqi_v7.py full 64
```

## Artifacts & SHA-256

Verified `.kmb` binaries are kept locally (excluded via `.gitignore`) and reproduced deterministically by the scripts above:
- `artifacts/invsqrt_baseline_np10.kmb`: `108a2af98c35f87fe9129b1c4aa938c8e72e1a5c620e5f1ed3bf9d019ca5cd96` (735 KB)
- `artifacts/invsqrt_final_m7_lowq_gc_ga.kmb`: `be648fc3ca3901bfa3beb4b32ec70b70a7dd334d0137e1ba93448bc9d966bbef` (433 KB)
- `artifacts/invsqrt_v20_sep_x21_q74.kmb`: `ff767b5f596126b086c5a059c024387a695380dc9d110e79be7777b756943e76` (408 KB)
- `artifacts/dqi_v7_full.kmb` (stored locally as `dqi_v7_full.kmb.gz`, 177 MB): `72850ace8541916482c1d39c33d9c61e4f49f97f771b3ad30482aad2766b7235` (1.49 GB uncompressed)

## Competition Eligibility & Rules Note

Mainland China is not on Kaggle's comprehensive U.S. embargo list, so solo participation on the leaderboard is generally permitted. Cash prize payout and institutional eligibility may still be affected by U.S. export-control lists, Google policies, or local regulations. Check the official Kaggle competition rules directly before submitting for prizes.

## License

Apache-2.0. See `LICENSE`.
