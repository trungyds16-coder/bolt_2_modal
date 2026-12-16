# Ab-Ag 4-Model Multi-Month Consensus Pipeline (v2.1)

Commercial-clean, Q1-grade multi-model structural consensus & Ground-Truth DockQ pipeline for Viral Antigen–Antibody / Nanobody complexes:
- **Boltz-2 (MIT)** — Modal `L40S` (48GB), supports covalent N-glycans (`NAG-NAG-FUC`)
- **OpenFold3 (Apache 2.0)** — Modal `A100-80GB`
- **ColabFold / AF2-Multimer v3 + AMBER GPU relax (MIT / Apache 2.0 + CC BY 4.0)** — Modal `A100-40GB` or Colab Pro A100 (`scripts/colab_a100_companion.py`)
- **Chai-1 (Apache 2.0)** — Modal `L40S` (48GB)

> See [`AUDIT_REPORT.md`](AUDIT_REPORT.md) for the v1->v2 technical audit and [`AUDIT_PROMPT_v2.1.md`](AUDIT_PROMPT_v2.1.md) for the full Q1 peer-review audit prompt.

## Recommended 2-Tier Q1 Study Design
1. **Tier 1 — Multi-Viral Zero-Leakage Benchmark (`N = 120–150` complexes, `--min_date 2024-01-01`):**
   Strictly post-cutoff for all 4 models (Boltz-2 `2023-06-01`, OpenFold3/AF2 `2021-09-30`, Chai-1 `2021-01-12`), sequence-deduplicated and stratified by viral family:
   ```bash
   python scripts/fetch_sabdab_viral_abag.py \
     --sabdab_tsv sabdab_summary_all.tsv \
     --min_date 2024-01-01 \
     --target_n 150 \
     --out_csv data/complexes_viral_150.csv
   ```
2. **Tier 2 — Mechanistic Escape & N343 Glycan Case Study (`N = 41` SARS-CoV-2 complexes):**
   Already included in [`data/complexes_41.csv`](data/complexes_41.csv) (S309 + core-fucosylated chitobiose glycan, CB6 epistasis, Panel-30 Omicron BA.1 including VHH nanobody).

## Multi-Month Execution ($0 Extra Cost on Modal $30/mo + Colab 200 CU)
1. **GitHub Secrets** (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`) + **Modal Secret** `rclone-config` (`RCLONE_CONF_TEXT`, `RCLONE_REMOTE`).
2. **CPU Init & MSA Cache (`$0` GPU):**
   - `stage=setup_weights`, `model_filter=all`
   - `stage=msa_cpu`, `model_filter=colabfold`, `start_idx=0`, `limit=150`
3. **Sliced GPU Execution (`--start-idx` + `--limit`):**
   - Month 1: `boltz2` (`0..150`) + `openfold3` (`0..75`) on Modal; `colabfold` (`0..150`) via `scripts/colab_a100_companion.py` on Colab Pro A100 sharing the same Drive `done.flag`.
   - Month 2: `openfold3` (`75..150`) + `chai1` (`0..150`) on Modal.
4. **Q1 Consensus & Ground-Truth Evaluation:**
   ```bash
   python scripts/analyze_consensus.py \
     --results_dir ./results \
     --csv_path data/complexes_viral_150.csv \
     --ground_truth_dir ./ground_truth_cifs \
     --out_csv consensus_summary.csv \
     --stats_out q1_stats.json
   ```
