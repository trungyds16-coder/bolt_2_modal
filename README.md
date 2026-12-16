# Ab-Ag 3-Model Consensus Pipeline on Modal (v2.0)

Automated, commercial-clean (`Boltz-2` MIT + `OpenFold3` Apache 2.0 + `ColabFold/AF2-Multimer v3` MIT/CC BY 4.0) 3-model structural consensus pipeline for Viral Antigen–Antibody / Nanobody complexes.

> Read [`AUDIT_REPORT.md`](AUDIT_REPORT.md) for the full 6-criteria technical audit, `$30/mo` Modal cost breakdown, license analysis, and smoke test checklist.

## Repository Layout
- `modal_pipeline.py` — Hardened Modal app (`setup_weights`, `msa_cpu`, `boltz2`, `openfold3`, `colabfold`)
- `.github/workflows/run_modal.yml` — Manual `workflow_dispatch` runner with concurrency guard
- `scripts/analyze_consensus.py` — Q1 cross-model analyzer (top-rank selection, `A/B/C -> A/H/L` chain normalization, Epitope/Paratope/Contact-Pair Jaccard, pairwise `iRMSD`, steric clashes, `ipTM`, `pDockQ`)
- `data/complexes_41.csv` — 41 SARS-CoV-2 RBD Ab/VHH complexes extracted from the Kaggle NIM notebooks (includes N343 glycan flags & VHH nanobody handling)
- `data/complexes_template.csv` — 1-row template CSV
- `tests/test_pipeline.py` — Unit tests for schema builders & consensus evaluator

## Setup (3 Manual Steps)
1. **GitHub Repository Secrets** (`Settings -> Secrets and variables -> Actions`):
   - `MODAL_TOKEN_ID`
   - `MODAL_TOKEN_SECRET`
2. **Modal Secret** (Modal Dashboard -> Secrets -> Create secret named **`rclone-config`**):
   - `RCLONE_CONF_TEXT`: contents of your `rclone.conf` (for `gdrive:` or Cloudflare `r2:`)
   - `RCLONE_REMOTE`: destination path (e.g., `gdrive:AbAg_Consensus_41`)
3. **Run the 5-Step Smoke Test (`limit=1`)** from GitHub **Actions -> Run Ab-Ag Consensus on Modal**:
   1. `stage=setup_weights`, `model_filter=all` (CPU only, `$0` GPU)
   2. `stage=msa_cpu`, `model_filter=colabfold`, `limit=1` (CPU only, `$0` GPU)
   3. `stage=boltz2`, `limit=1` (L40S)
   4. `stage=openfold3`, `limit=1` (A100-80GB) & `stage=colabfold`, `limit=1`, `msa_mode=cpu_cached` (A100-40GB)
   5. Re-run `stage=boltz2`, `limit=1` (must return `skipped`) and run:
      ```bash
      python scripts/analyze_consensus.py --results_dir ./results --csv_path data/complexes_41.csv --out_csv consensus_summary.csv
      ```
