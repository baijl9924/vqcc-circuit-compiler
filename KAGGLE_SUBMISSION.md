# Kaggle VQCC Submission Guide (60 Seconds)

Target competition: Google Quantum AI Verifiable Quantum Circuit Compilation (`161954`).
Entry/merger deadline: 2027-01-13. Final submission deadline: 2027-01-20.
Winning-code license requirement: Apache-2.0 (covered by `LICENSE`).

## Ready-to-Upload Artifacts

Local verified outputs in `/root/.gemini/antigravity/scratch/earn-100/quantum-vqcc/artifacts/`:
- `invsqrt_final_m7_lowq_gc_ga.kmb` (433 KB, SHA-256 `be648fc3ca3901bfa3beb4b32ec70b70a7dd334d0137e1ba93448bc9d966bbef`): `Q=82`, `Toff=2,884`, `T=1`, `n_rot=86`, `Teq=3,505.3`, `Score=287,432.7`, `w/tol=0.909` (7.23x vs Google baseline `2,076,774.2`, 8.14x vs local baseline `2,339,700.6`). Verified on all 3,133,452 inputs single-shot plus 4,194,304 HMR-randomized shots (65,536 x 64, zero errors).
- `dqi_v5_m1_d2_tau37.kmb` (1.12 GB, SHA-256 `6d24f5ae33697c3db1d8c880decbd273da5d137f866b793d36b8a2586131fafd`): `Q=1,954`, `Toff=874,405`, `ops=74,739,239`, verified on 16,384 DQI-distribution shots (`val_err=3`, `ph_err=1`, total `0.0244%`). Measured `N=16,384` score `5.5537e+12` (4.40x vs `2.4441e+13`); extrapolated `N=102,400` score at `k=25`: `4.2265e+12` (5.78x).
- `invsqrt_final_m8_lowq_gc_ga.kmb` (705 KB, backup lower-qubit option): `Q=79`, `Toff=3,191`, `Score=299,225.6`, `w/tol=0.839`.

## 60-Second Submission Steps

1. Accept the competition rules on Kaggle (`kaggle.com/competitions/161954`) and download the official `verifiers/` package and `sample_submission` layout (which also unlocks the 128 MB FeMoCo `FCIDUMP` for `dfthcsos`).
2. Run the official verifiers locally on the two ready `.kmb` files before packing (our local `src/verifiers.py` mirrors `arXiv:2610.23832`, so always confirm with the official Kaggle scripts):
   ```bash
   python verifiers/invsqrt/verify_submission_invsqrt.py artifacts/invsqrt_final_m7_lowq_gc_ga.kmb
   python verifiers/dqi/verify_submission_dqi.py artifacts/dqi_v5_m1_d2_tau37.kmb
   ```
3. To unlock Benchmark III (`dfthcsos`), place the downloaded FeMoCo `FCIDUMP` into your working directory, run the official sample generator for `dfthcsos` (or plug in an optimized `ANGLE_k` QROM loader within the 128-qubit cap), and verify with `verifiers/dfthcsos/`.
4. Package `invsqrt.kmb` (copy of `invsqrt_final_m7_lowq_gc_ga.kmb`), `dqi.kmb` (copy of `dqi_v5_m1_d2_tau37.kmb`), and `dfthcsos/` matching the exact filenames inside `sample_submission.zip`, then upload via the Kaggle UI or `kaggle competitions submit`.

## Caveats

- Check Kaggle's exact `submission.zip` schema and any size limit before uploading `dqi_v5_m1_d2_tau37.kmb` (1.12 GB uncompressed, compresses substantially under deflate/zip since ~88% of operations are CNOTs).
- Mainland China solo participation is generally permitted (not under comprehensive U.S. embargo), but verify the official Kaggle Competition Rules for cash prize payout and export-control eligibility.
- Public Apache-2.0 baselines in `kickmix-engine` report scores of `100,568.50` (`invsqrt`, 20.65x) and `3.7737e+11` (`dqi`, 64.8x). These circuits are self-contained clean-room Apache-2.0 implementations starting from the published math in `arXiv:2610.22367` and `arXiv:2610.23832`.
