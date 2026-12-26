# Kaggle VQCC Submission Guide (60 Seconds)

Target competition: Google Quantum AI Verifiable Quantum Circuit Compilation (`161954`).
Entry/merger deadline: 2027-01-13. Final submission deadline: 2027-01-20.
Winning-code license requirement: Apache-2.0 (covered by `LICENSE`).

## Ready-to-Upload Artifacts

Local verified outputs in `/root/.gemini/antigravity/scratch/earn-100/quantum-vqcc/artifacts/`:
- `invsqrt_v20_sep_x21_q74.kmb` (408 KB, SHA-256 `ff767b5f596126b086c5a059c024387a695380dc9d110e79be7777b756943e76`): `Q=72`, `Toff=3,198`, `T=1`, `Z_POW=88`, `n_rot=86`, `eps=2.0980e-13`, `Teq=3,819.3`, `Score=274,988.0`, `w/tol=0.909` (7.55x vs Google baseline `2,076,774.2`, 8.51x vs local baseline `2,339,700.6`). Verified on all 3,133,452 domain inputs single-shot plus 4,194,304 HMR-randomized shots (65,536 x 64, zero errors).
- `dqi_v7_full.kmb.gz` (177 MB gzipped; uncompressed `1,490.8 MB`, SHA-256 `72850ace8541916482c1d39c33d9c61e4f49f97f771b3ad30482aad2766b7235`): `Q=1,886`, `Toff=768,594`, `ops=96,114,537`, verified on 16,384 DQI-distribution shots (`val_err=0`, `ph_err=1`, total `0.0061%`). Measured `N=16,384` score `4.4098e+12` (5.54x vs `2.4441e+13`); extrapolated `N=102,400` score at `k=6`: `3.3259e+12` (7.35x); at `k=0`: `3.2568e+12` (7.50x).
- `invsqrt_final_m7_lowq_gc_ga.kmb` (433 KB, previous v1 best backup): `Q=82`, `Toff=2,884`, `Score=287,432.7` (7.23x), `w/tol=0.909`.

## 60-Second Submission Steps

1. Accept the competition rules on Kaggle (`kaggle.com/competitions/161954`) and download the official `verifiers/` package and `sample_submission` layout (which also unlocks the 128 MB FeMoCo `FCIDUMP` for `dfthcsos`).
2. Decompress `dqi_v7_full.kmb.gz` (`gunzip -k artifacts/dqi_v7_full.kmb.gz`) and run the official verifiers locally before packing (our local `src/verifiers.py` mirrors `arXiv:2610.23832`, so always confirm with the official Kaggle scripts):
   ```bash
   python verifiers/invsqrt/verify_submission_invsqrt.py artifacts/invsqrt_v20_sep_x21_q74.kmb
   python verifiers/dqi/verify_submission_dqi.py artifacts/dqi_v7_full.kmb
   ```
3. To unlock Benchmark III (`dfthcsos`), place the downloaded FeMoCo `FCIDUMP` into your working directory, run the official sample generator for `dfthcsos` (or plug in an optimized `ANGLE_k` QROM loader within the 128-qubit cap), and verify with `verifiers/dfthcsos/`.
4. Package `invsqrt.kmb` (copy of `invsqrt_v20_sep_x21_q74.kmb`), `dqi.kmb` (copy of `dqi_v7_full.kmb`), and `dfthcsos/` matching the exact filenames inside `sample_submission.zip`, then upload via the Kaggle UI or `kaggle competitions submit`.

## Caveats

- Check Kaggle's exact `submission.zip` schema and any size limit before uploading `dqi_v7_full.kmb` (1.49 GB uncompressed, 177 MB gzipped).
- Benchmark III (`dfthcsos`) cannot be built or verified without the gated FeMoCo `FCIDUMP` and official `verifiers/` files from Kaggle.
- Mainland China solo participation is generally permitted (not under comprehensive U.S. embargo), but verify the official Kaggle Competition Rules for cash prize payout and export-control eligibility.
- Public Apache-2.0 baselines in `kickmix-engine` report scores of `100,568.50` (`invsqrt`, 20.65x) and `3.7737e+11` (`dqi`, 64.8x). These circuits are self-contained clean-room Apache-2.0 implementations starting from the published math in `arXiv:2610.22367` and `arXiv:2610.23832`.
