# Ab-Ag 4-Model Strict 1-Platform-1-Model Pipeline (v2.5 — Unified Single-MSA SSoT)

Commercial-clean, Q1-grade multi-model structural consensus & Ground-Truth DockQ pipeline for Viral Antigen–Antibody / Nanobody complexes with **ONE canonical MSA cache (`msa_cache/chains/{sha}.a3m`)** and **strict CPU-Prep vs Zero-Wait Pure-GPU** gates across 4 dedicated platforms:

| Platform | Dedicated Model / Role | Quota / Budget |
| :--- | :--- | :--- |
| **1. NVIDIA BioNeMo NIM** (GitHub Actions CPU) | **100% Boltz-2** (`41` Tier-2 via `boltz_2` + `130` Tier-1 via [`scripts/run_boltz2_nim_csv.py`](scripts/run_boltz2_nim_csv.py); reuses `msa_cache/chains/` capped `<= 500` seqs) | Free `1,000` credits (`$0` GPU) |
| **2. Modal** (GitHub Actions) | **`prep_cpu`** (OpenFold3 `<0.5.0` weights + unified `msa_cache/chains/{sha}.a3m` SSoT importing Drive + legacy NVIDIA NIM Part A/B/C `_msa_cache`) + **100% OpenFold3** (`A100-80GB`, CPU pre-flight verified) | `$30/mo × 2` (`$0` GPU during prep) |
| **3. Lightning AI Studio** | **100% Chai-1** ([`scripts/lightning_gpu_companion.py`](scripts/lightning_gpu_companion.py): `--mode prep_cpu` pulls `msa_cache/chains/` & builds local `.aligned.pqt` → `--mode fold` on GPU Studio) | `$25` M1 + `$15` M2 (`$2.71/hr`) |
| **4. Google Colab Pro** | **100% AF2-Multimer v3** ([`scripts/colab_a100_companion.py`](scripts/colab_a100_companion.py): `--mode prep_cpu` checks `msa_cache/chains/` → `--mode fold --strict_cached_msa` assembles multimer `.a3m` in `/tmp` on A100) + `--mode audit` + `--mode analyze` | `200 CU/mo` + free CPU |

> See [`AUDIT_REPORT.md`](AUDIT_REPORT.md) for the v1→v2 audit and [`AUDIT_PROMPT_v2.1.md`](AUDIT_PROMPT_v2.1.md) for the Q1 peer-review checklist.

---

## 1. 2-Tier Q1 Study Design
1. **Tier 1 — Zero-Leakage Multi-Viral Benchmark (`N = 120–150`, `--min_date 2024-01-01`):**
   Post-cutoff across all 4 models (Boltz-2 `2023-06-01`, OpenFold3 `<0.5.0` `2021-09-30`, AF2-Multimer `2021-09-30`, Chai-1 `2021-01-12`), locally deduplicated (`local_seq_identity`, RBD-vs-Spike safe), `max_total_len <= 1000` aa, VHH quota (`--min_vhh_fraction 0.15`), and CDR-H3/method stratification:
   ```bash
   python scripts/fetch_sabdab_viral_abag.py \
     --sabdab_tsv sabdab_summary_all.tsv \
     --min_date 2024-01-01 \
     --max_total_len 1000 \
     --target_n 150 \
     --out_csv data/complexes_viral_150.csv
   ```
   *(Pass `--pre_cutoff_csv <pre_2023_refs.csv>` for strict sequence-disjointness against pre-2023-06-01 PDB complexes.)*

2. **Tier 2 — Mechanistic Escape & N343 Glycan Case Study (`N = 41` SARS-CoV-2 complexes):**
   Included in [`data/complexes_41.csv`](data/complexes_41.csv) (S309 + `NAG-NAG-FUC` at N343, CB6 epistasis, Panel-30 Omicron BA.1 including VHH nanobody).

---

## 2. Execution Playbook (Zero GPU Idle Wait)

### Step A — Secrets
- **GitHub Secrets:** `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `NVIDIA_API_KEY`, `RCLONE_CONF_TEXT` (or `RCLONE_CONF`), optional `RCLONE_REMOTE` (e.g. `trungyds:AbAg_Consensus_42`).
- **Modal Secret `rclone-config`:** `RCLONE_CONF_TEXT` + `RCLONE_REMOTE`.

### Step B — Boltz-2 on NVIDIA NIM (`$0` Modal / `$0` GPU)
1. Let `boltz_2` finish `159/159` for Tier 2, then import **only `seed_42`** via [`.github/workflows/run_boltz2_nim_csv.yml`](.github/workflows/run_boltz2_nim_csv.yml) (`mode=import_legacy_nim`, `csv_path=data/complexes_41.csv`, `limit=41`), and disable the cron in `boltz_2`.
2. Run Tier 1 (`data/complexes_viral_150.csv`) via `run_boltz2_nim_csv.yml` (`mode=predict`, `limit=25`).

### Step C — 1-Shot Unified MSA CPU Prep on Modal (`$0` GPU)
Dispatch [`.github/workflows/run_modal.yml`](.github/workflows/run_modal.yml) with `stage=prep_cpu`, `start_idx=0`, `limit=130`:
- Downloads & pins `openfold3<0.5.0` (`2021-09-30` cutoff).
- Auto-imports existing Drive `msa_cache/chains/*.a3m` AND legacy NVIDIA NIM Part A/B/C `_msa_cache/*.json`, fetches only missing chains once on CPU, and checkpoints every 10 chains into the **single unified Drive cache** `AbAg_Consensus_42/msa_cache/chains/{sha}.a3m` shared by all 4 models (zero duplicate Drive folders!).

### Step D — Prep-First, Pure-GPU Folding (Zero Overlap)
- **Modal (`run_modal.yml`, `stage=openfold3`, `limit=20`):** CPU pre-flight gate verifies 100% of weights + `msa_cache/chains/` before starting `A100-80GB`.
- **Lightning AI (Chai-1 dedicated, `$25` M1 + `$15` M2 @ `$2.71/hr`):**
  ```bash
  # 0. One-time CPU Studio setup (installs rclone + chai_lab + pyarrow):
  bash scripts/setup_lightning_chai1.sh
  # Connect Drive once (same base64 secret as Modal's rclone-config, or save ~/.config/rclone/rclone.conf):
  export RCLONE_CONF_TEXT="<base64_rclone_conf>"
  # 1. CPU Studio ($0 GPU): download weights, pull msa_cache/chains/, convert local .aligned.pqt (.done_<hash>)
  python scripts/lightning_gpu_companion.py --mode prep_cpu --csv data/complexes_viral_150.csv
  # 2. Switch to GPU Studio: pure GPU fold (refuses to run if weights or .done_<hash> missing)
  python scripts/lightning_gpu_companion.py --mode fold --csv data/complexes_viral_150.csv --start_idx 0 --limit 150
  ```
- **Colab Pro (AF2-Multimer v3 dedicated, `200 CU/mo`):**
  ```bash
  # 1. Free Colab CPU: verify 100% unified msa_cache/chains/ & pre-cache AF2 params
  python scripts/colab_a100_companion.py --mode prep_cpu --csv data/complexes_viral_150.csv --drive_root /content/drive/MyDrive/AbAg_Consensus_42 --download_weights
  # 2. Colab Pro A100: assembles multimer .a3m in /tmp on the fly + pure GPU fold (< 3h per 35 complexes)
  python scripts/colab_a100_companion.py --mode fold --csv data/complexes_viral_150.csv --drive_root /content/drive/MyDrive/AbAg_Consensus_42 --start_idx 0 --limit 35 --num_relax 1
  ```

### Step E — Cross-Check Audit & Q1 Evaluation (Free Colab CPU)
```bash
python scripts/colab_a100_companion.py \
  --mode audit --csv data/complexes_viral_150.csv \
  --drive_root /content/drive/MyDrive/AbAg_Consensus_42

python scripts/colab_a100_companion.py \
  --mode analyze --csv data/complexes_viral_150.csv \
  --drive_root /content/drive/MyDrive/AbAg_Consensus_42 \
  --ground_truth_dir /content/drive/MyDrive/AbAg_Consensus_42/ground_truth_cifs
```
