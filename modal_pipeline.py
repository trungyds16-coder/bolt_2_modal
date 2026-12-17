"""
Ab-Ag 4-Model Strict 1-Platform-1-Model Consensus Pipeline (v2.5 — Unified Single-MSA SSoT)

Compute Allocation (1 Platform = 1 Model) with ONE Shared MSA Cache (`msa_cache/chains/{sha}.a3m`):
  1. NVIDIA BioNeMo NIM (1,000 free credits, GitHub Actions CPU):
       - 100% Boltz-2 (`scripts/run_boltz2_nim_csv.py`): reads unified `msa_cache/chains/{sha}.a3m`
         (capped <= 500 seqs for NIM) first; any missing chain fetched via NIM is exported back to
         `msa_cache/chains/{sha}.a3m`.
  2. Modal (GitHub Actions, $30/mo x 2):
       - `prep_cpu` ($0 GPU): Downloads OpenFold3 (<0.5.0) weights, imports existing Drive
         `msa_cache/chains/*.a3m` + legacy NVIDIA NIM `_msa_cache/msa_*.json` (Part A/B/C), fetches
         only missing chains once on CPU, and checkpoints every 10 chains to `/vol/msa/chains/` and
         Drive `msa_cache/chains/`.
       - `openfold3` (A100-80GB): Pure GPU only! Pre-flight CPU check verifies 100% of
         weights + MSAs exist (auto-syncing from Drive `msa_cache/chains/` if needed) BEFORE
         spawning any A100-80GB container.
  3. Lightning AI Studio ($25 M1 + $15 M2 @ $2.71/hr):
       - 100% Chai-1 (`scripts/lightning_gpu_companion.py`): `--mode prep_cpu` on CPU Studio
         ($0 GPU) pulls unified `msa_cache/chains/` and converts `.aligned.pqt` locally with `.done_{h}`
         checkpoints -> `--mode fold` on GPU Studio (pure GPU, zero downloads/MSA waits).
  4. Google Colab Pro (200 CU/mo + free CPU):
       - 100% AF2-Multimer v3 (`scripts/colab_a100_companion.py`): `--mode prep_cpu` verifies
         unified `msa_cache/chains/` (zero Drive multimer duplication) -> `--mode fold --strict_cached_msa`
         assembles multimer `.a3m` in `/tmp` on the fly on A100 -> `--mode audit` & `--mode analyze`.
"""

from __future__ import annotations

import base64
import configparser
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import modal

APP_NAME = "ab-ag-consensus"
VOL_NAME = "ab-ag-weights-and-msa"
VOL_PATH = "/vol"
MMSEQS2_API_URL = "https://api.colabfold.com"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
rclone_secret = modal.Secret.from_name("rclone-config")

# --- Isolated Images with Pinned Versions (Zero-Leakage & Reproducible CUDA) ---
base_cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("rclone", "curl", "tar", "git")
    .pip_install("requests", "pyyaml")
)

# CRITICAL: openfold3 < 0.5.0 locks PDB training cutoff at 2021-09-30
# (openfold3 >= 0.5.0 switches default weights to OpenBind-0 with cutoff 2025-06-30).
openfold3_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("rclone", "curl", "git", "wget", "kalign", "build-essential", "libxrender1", "libxext6", "libsm6")
    .pip_install("openfold3[cuequivariance]>=0.4.0,<0.5.0")
)

# Isolated Boltz-2 image (MIT open-weights, cutoff 2023-06-01, CUDA/cuEquivariance kernels)
boltz2_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("rclone", "curl", "git", "wget", "build-essential", "libxrender1", "libxext6", "libsm6")
    .pip_install("boltz[cuda]>=2.2.0")
)


# =====================================================================
# RCLONE & ATOMIC CHECKPOINT HELPERS
# =====================================================================
def decode_rclone_conf(raw_conf: str) -> tuple[str, str]:
    """Parses raw or base64-encoded rclone INI config and detects the Drive remote section name."""
    txt = raw_conf.strip()
    if "[" not in txt and "type" not in txt:
        try:
            dec = base64.b64decode(txt).decode("utf-8", errors="ignore").strip()
            if "[" in dec and "type" in dec:
                txt = dec
        except Exception:
            pass
    if "\\n" in txt and "\n" not in txt:
        txt = txt.replace("\\n", "\n")

    cp = configparser.ConfigParser(interpolation=None)
    cp.read_string(txt)
    sections = cp.sections()
    if not sections:
        raise ValueError("RCLONE_CONF_TEXT does not contain a valid [remote] section.")
    drive_secs = [s for s in sections if cp.get(s, "type", fallback="").strip().lower() == "drive"]
    detected = drive_secs[0] if drive_secs else sections[0]
    return txt.rstrip() + "\n", detected


def _write_rclone_conf() -> tuple[str, str]:
    """Writes RCLONE_CONF_TEXT (or RCLONE_CONF) to a restricted temp file (0600)."""
    raw = os.environ.get("RCLONE_CONF_TEXT") or os.environ.get("RCLONE_CONF")
    if not raw:
        raise KeyError("Missing RCLONE_CONF_TEXT (or RCLONE_CONF) in environment.")
    conf_txt, detected_remote = decode_rclone_conf(raw)

    fd, conf_path = tempfile.mkstemp(prefix="rclone_", suffix=".conf")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(conf_txt)
        os.chmod(conf_path, 0o600)
    except Exception:
        _cleanup_rclone_conf(conf_path)
        raise

    raw_remote = (os.environ.get("RCLONE_REMOTE") or f"{detected_remote}:AbAg_Consensus_42").strip().rstrip("/")
    remote_root = f"{detected_remote}:{raw_remote}" if ":" not in raw_remote else raw_remote
    return conf_path, remote_root


def _cleanup_rclone_conf(conf_path: str | None) -> None:
    if conf_path and os.path.exists(conf_path):
        try:
            os.remove(conf_path)
        except OSError:
            pass


def remote_exists(rel_path: str, retries: int = 3) -> bool:
    """
    Checks whether a remote file/prefix exists.
    Distinguishes 'not found' (exit 3 / empty stdout) from transient/auth errors so
    network hiccups never silently trigger duplicate GPU runs.
    """
    last_err = ""
    for attempt in range(retries):
        conf_path = None
        try:
            conf_path, remote_root = _write_rclone_conf()
            res = subprocess.run(
                ["rclone", "lsf", f"{remote_root}/{rel_path}", "--config", conf_path],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if res.returncode == 0:
                return bool(res.stdout.strip())
            stderr_l = res.stderr.lower()
            if res.returncode == 3 or "not found" in stderr_l or "doesn't exist" in stderr_l:
                return False
            last_err = f"exit {res.returncode}: {res.stderr.strip()[:300]}"
        finally:
            _cleanup_rclone_conf(conf_path)
        if attempt + 1 < retries:
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"rclone lsf failed after {retries} attempts for {rel_path}: {last_err}")


def validate_struct_outputs(local_dir: str, min_bytes: int = 1024) -> list[Path]:
    """Ensures at least one non-trivial .cif or .pdb output exists before syncing."""
    root = Path(local_dir)
    valid = [
        p
        for ext in ("*.cif", "*.pdb")
        for p in root.rglob(ext)
        if p.is_file() and p.stat().st_size >= min_bytes
    ]
    if not valid:
        raise RuntimeError(f"No valid .cif/.pdb (>= {min_bytes} bytes) produced in {local_dir}")
    return valid


def validate_model_outputs(
    local_dir: str,
    model_name: str | None = None,
    min_bytes: int = 1024,
) -> list[Path]:
    """Validates both structure files (>= min_bytes) AND model-specific confidence artifacts."""
    valid_structs = validate_struct_outputs(local_dir, min_bytes=min_bytes)
    root = Path(local_dir)
    if model_name == "boltz2":
        confs = [p for p in root.rglob("confidence_*_model_*.json") if p.is_file() and p.stat().st_size > 10]
        if not confs:
            raise RuntimeError(f"Boltz-2 output in {local_dir} missing confidence_*_model_*.json")
    elif model_name == "openfold3":
        confs = [p for p in root.rglob("*_confidences_aggregated.json") if p.is_file() and p.stat().st_size > 10]
        if not confs:
            raise RuntimeError(f"OpenFold3 output in {local_dir} missing *_confidences_aggregated.json")
    elif model_name == "chai1":
        confs = [p for p in root.rglob("scores.model_idx_*.npz") if p.is_file() and p.stat().st_size > 10]
        if not confs:
            raise RuntimeError(f"Chai-1 output in {local_dir} missing scores.model_idx_*.npz")
    return valid_structs


def sync_to_remote(local_dir: str, rel_subpath: str, model_name: str | None = None) -> list[Path]:
    """Validates model outputs and uploads directory contents (without done.flag) to remote."""
    valid_files = validate_model_outputs(local_dir, model_name=model_name)
    conf_path = None
    try:
        conf_path, remote_root = _write_rclone_conf()
        res = subprocess.run(
            [
                "rclone",
                "copy",
                local_dir,
                f"{remote_root}/{rel_subpath}",
                "--config",
                conf_path,
                "--exclude",
                "done.flag",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"rclone copy failed (exit {res.returncode}): {res.stderr.strip()[:400]}")
        return valid_files
    finally:
        _cleanup_rclone_conf(conf_path)


def upload_done_flag(rel_subpath: str, metadata: dict) -> None:
    """Uploads done.flag ONLY AFTER sync_to_remote() has succeeded."""
    conf_path = None
    flag_path = None
    try:
        conf_path, remote_root = _write_rclone_conf()
        fd, flag_path = tempfile.mkstemp(prefix="done_", suffix=".flag")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        res = subprocess.run(
            [
                "rclone",
                "copyto",
                flag_path,
                f"{remote_root}/{rel_subpath}/done.flag",
                "--config",
                conf_path,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"rclone copyto done.flag failed (exit {res.returncode}): {res.stderr.strip()[:400]}")
    finally:
        _cleanup_rclone_conf(conf_path)
        if flag_path and os.path.exists(flag_path):
            try:
                os.remove(flag_path)
            except OSError:
                pass


# =====================================================================
# MSA HASHING, FORMAT CONVERTERS & INPUT BUILDERS (Pure Python)
# =====================================================================
def _is_truthy(val: object) -> bool:
    return str(val or "").strip().lower() in {"1", "true", "yes", "y"}


def seq_hash(seq: str) -> str:
    return hashlib.sha256(seq.strip().encode("utf-8")).hexdigest()[:16]


def parse_a3m_records(a3m_text: str) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    header: str | None = None
    buf: list[str] = []
    for raw in a3m_text.splitlines():
        line = raw.strip().replace("\x00", "")
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            if header is not None and buf:
                records.append((header, "".join(buf)))
            header = line[1:].strip()
            buf = []
        else:
            buf.append(line)
    if header is not None and buf:
        records.append((header, "".join(buf)))
    return records


def a3m_to_boltz_csv(a3m_text: str, query_seq: str, max_rows: int = 4096) -> str:
    """Utility converter: single-chain A3M -> Boltz-2 MSA CSV (`key,sequence`)."""
    q = query_seq.strip()
    out_lines = ["key,sequence", f"0,{q}"]
    seen = {q}
    for _, seq in parse_a3m_records(a3m_text):
        cleaned = re.sub(r"[a-z]", "", seq).strip()
        if not cleaned or len(cleaned) != len(q) or cleaned in seen:
            continue
        seen.add(cleaned)
        out_lines.append(f"-1,{cleaned}")
        if len(out_lines) - 1 >= max_rows:
            break
    return "\n".join(out_lines) + "\n"


def nim_msa_json_to_a3m(msa_dict: dict, query_seq: str) -> str:
    """Converts NVIDIA MSA-Search NIM cached JSON (`Uniref30_2302` / `colabfold_envdb_202108`) into canonical `.a3m`."""
    q_clean = query_seq.strip()
    if not q_clean:
        raise ValueError("query_seq must be non-empty")

    alignments = msa_dict.get("alignments") if isinstance(msa_dict.get("alignments"), dict) else msa_dict
    if not isinstance(alignments, dict) or not alignments:
        raise ValueError("Invalid NIM MSA JSON: missing alignments mapping")

    db_keys = list(alignments.keys())
    if len(db_keys) > 1:
        db_keys = [k for k in db_keys if k.lower() != "colabfold"]
    db_keys.sort(key=lambda k: (0 if "uniref" in k.lower() else 1, k.lower()))

    merged: list[tuple[str, str]] = [("101", q_clean)]
    seen = {q_clean}
    for db_name in db_keys:
        fmt_map = alignments.get(db_name)
        if not isinstance(fmt_map, dict):
            continue
        rec = None
        for fk, rv in fmt_map.items():
            if fk.lower() == "a3m":
                rec = rv
                break
        if rec is None:
            continue
        a3m_raw = rec.get("alignment", "") if isinstance(rec, dict) else (rec if isinstance(rec, str) else "")
        if not a3m_raw:
            continue
        for hdr, hseq in parse_a3m_records(a3m_raw):
            aligned_cols = re.sub(r"[a-z]", "", hseq)
            if len(aligned_cols) != len(q_clean) or hseq in seen:
                continue
            seen.add(hseq)
            merged.append((hdr, hseq))

    return "\n".join(f">{h}\n{s}" for h, s in merged) + "\n"


def assemble_colabfold_multimer_a3m(chain_seqs: list[str], chain_a3ms: list[str]) -> str:
    """Builds a valid ColabFold multimer .a3m from per-chain .a3m files for Colab Pro A100."""
    if len(chain_seqs) != len(chain_a3ms) or not chain_seqs:
        raise ValueError("chain_seqs and chain_a3ms must be non-empty and equal length")
    lengths = [len(s.strip()) for s in chain_seqs]
    header_line = f"#{','.join(str(x) for x in lengths)}\t{','.join('1' for _ in lengths)}"
    tags = [str(101 + i) for i in range(len(chain_seqs))]
    lines = [
        header_line,
        ">" + "\t".join(tags),
        "".join(s.strip() for s in chain_seqs),
    ]

    for idx, (qseq, a3m_text) in enumerate(zip(chain_seqs, chain_a3ms)):
        left_gaps = "-" * sum(lengths[:idx])
        right_gaps = "-" * sum(lengths[idx + 1 :])
        q_clean = qseq.strip()
        lines.append(f">{tags[idx]}")
        lines.append(f"{left_gaps}{q_clean}{right_gaps}")
        seen = {q_clean}
        for hdr, seq in parse_a3m_records(a3m_text):
            seq_no_ins = re.sub(r"[a-z]", "", seq)
            if seq == q_clean or seq_no_ins == q_clean or seq in seen:
                continue
            seen.add(seq)
            lines.append(f">{hdr}")
            lines.append(f"{left_gaps}{seq}{right_gaps}")
    return "\n".join(lines) + "\n"


def build_boltz_yaml(row: dict, msa_paths: dict[str, str] | None = None) -> str:
    """Builds Boltz-2 YAML input (kept for self-hosted commercial Boltz-2 portability)."""
    msa_paths = msa_paths or {}
    lines = ["version: 1", "sequences:"]
    ag_seq = row["antigen_seq"].strip()

    chains = [("A", ag_seq), ("H", row["heavy_seq"].strip())]
    light = (row.get("light_seq") or "").strip()
    if light:
        chains.append(("L", light))

    for cid, seq in chains:
        lines.append("  - protein:")
        lines.append(f"      id: {cid}")
        lines.append(f"      sequence: {seq}")
        if cid in msa_paths and msa_paths[cid]:
            lines.append(f"      msa: {msa_paths[cid]}")

    if _is_truthy(row.get("glycan_n343")):
        site_raw = str(row.get("glycan_site_idx") or "11").strip()
        site_idx = int(site_raw)
        if site_idx < 1 or site_idx > len(ag_seq) or ag_seq[site_idx - 1] != "N":
            aa = ag_seq[site_idx - 1] if 1 <= site_idx <= len(ag_seq) else "OUT_OF_RANGE"
            raise ValueError(
                f"glycan_n343=true for {row.get('complex_id')} requires Asn ('N') at 1-based "
                f"glycan_site_idx={site_idx}, found '{aa}'"
            )
        for gid, ccd in [("G1", "NAG"), ("G2", "NAG"), ("G3", "FUC")]:
            lines.append("  - ligand:")
            lines.append(f"      id: {gid}")
            lines.append(f"      ccd: {ccd}")
        lines.append("constraints:")
        for a1, a2 in [
            (f"[A, {site_idx}, ND2]", "[G1, 1, C1]"),
            ("[G1, 1, O4]", "[G2, 1, C1]"),
            ("[G1, 1, O6]", "[G3, 1, C1]"),
        ]:
            lines.append("  - bond:")
            lines.append(f"      atom1: {a1}")
            lines.append(f"      atom2: {a2}")

    return "\n".join(lines) + "\n"


def build_openfold3_json(
    row: dict,
    main_msas: dict[str, list[str]] | None = None,
    paired_msas: dict[str, list[str]] | None = None,
) -> str:
    """Builds OpenFold3 InferenceQuerySet JSON; omits Light chain cleanly for VHH/nanobodies."""
    main_msas = main_msas or {}
    paired_msas = paired_msas or {}

    chain_specs = [("A", row["antigen_seq"].strip()), ("H", row["heavy_seq"].strip())]
    light = (row.get("light_seq") or "").strip()
    if light:
        chain_specs.append(("L", light))

    chains = []
    for cid, seq in chain_specs:
        entry: dict = {
            "molecule_type": "protein",
            "chain_ids": [cid],
            "sequence": seq,
        }
        if cid in main_msas and main_msas[cid]:
            entry["main_msa_file_paths"] = main_msas[cid]
        if cid in paired_msas and paired_msas[cid]:
            entry["paired_msa_file_paths"] = paired_msas[cid]
        chains.append(entry)

    payload = {
        "queries": {
            row["complex_id"].strip(): {
                "chains": chains,
                "use_msas": True,
            }
        }
    }
    return json.dumps(payload, indent=2)


def build_colabfold_fasta(row: dict) -> str:
    """Builds ColabFold multimer FASTA with colon-separated chains (A:H or A:H:L)."""
    seqs = [row["antigen_seq"].strip(), row["heavy_seq"].strip()]
    light = (row.get("light_seq") or "").strip()
    if light:
        seqs.append(light)
    return f">{row['complex_id'].strip()}\n{':'.join(seqs)}\n"


def build_chai1_fasta(row: dict) -> str:
    """Builds Chai-1 FASTA input (`>protein|name=...`); omits light chain cleanly for VHH."""
    blocks = [
        f">protein|name=antigen\n{row['antigen_seq'].strip()}",
        f">protein|name=heavy\n{row['heavy_seq'].strip()}",
    ]
    light = (row.get("light_seq") or "").strip()
    if light:
        blocks.append(f">protein|name=light\n{light}")
    return "\n".join(blocks) + "\n"


def check_openfold3_assets_on_disk(weights_dir: Path, chains_dir: Path, rows: list[dict]) -> dict:
    """Pure helper validating OpenFold3 weights & 100% of required chain .a3m files on disk."""
    pt_files = list(weights_dir.rglob("*.pt")) if weights_dir.exists() else []
    if not pt_files:
        raise RuntimeError(f"OpenFold3 weights missing under {weights_dir}. Run stage=prep_cpu first.")

    missing: list[str] = []
    checked_hashes: set[str] = set()
    for r in rows:
        cid = r["complex_id"].strip()
        for col in ("antigen_seq", "heavy_seq", "light_seq"):
            s = (r.get(col) or "").strip()
            if not s:
                continue
            h = seq_hash(s)
            checked_hashes.add(h)
            p = chains_dir / f"{h}.a3m"
            if not p.exists() or p.stat().st_size <= 10:
                missing.append(f"{cid}:{col}:{h}")

    if missing:
        raise RuntimeError(
            f"Missing {len(missing)} pre-computed .a3m MSA files (first 5: {missing[:5]}). "
            "Run stage=prep_cpu or stage=msa_cpu on CPU BEFORE starting A100-80GB GPUs!"
        )
    return {"weights_pts": len(pt_files), "verified_unique_msas": len(checked_hashes), "n_rows": len(rows)}


def check_boltz2_assets_on_disk(
    weights_dir: Path,
    chains_dir: Path,
    rows: list[dict],
    min_ckpt_bytes: int = 500_000_000,
) -> dict:
    """Pure helper validating Boltz-2 weights (boltz2_conf.ckpt + mols/) and 100% of required chain .a3m files."""
    ckpt = weights_dir / "boltz2_conf.ckpt"
    mols_dir = weights_dir / "mols"
    if not ckpt.is_file() or ckpt.stat().st_size < min_ckpt_bytes:
        raise RuntimeError(
            f"Boltz-2 checkpoint missing or incomplete at {ckpt}. Run stage=setup_boltz2_weights first."
        )
    if not mols_dir.is_dir() or not any(mols_dir.iterdir()):
        raise RuntimeError(
            f"Boltz-2 CCD mols/ directory missing or empty under {mols_dir}. Run stage=setup_boltz2_weights first."
        )
    missing: list[str] = []
    checked_hashes: set[str] = set()
    for r in rows:
        for col in ("antigen_seq", "heavy_seq", "light_seq"):
            seq = (r.get(col) or "").strip()
            if not seq:
                continue
            h = seq_hash(seq)
            if h in checked_hashes:
                continue
            checked_hashes.add(h)
            if not (chains_dir / f"{h}.a3m").exists():
                missing.append(f"{r.get('complex_id')}:{col}:{h}")
    if missing:
        raise RuntimeError(
            f"Missing {len(missing)} pre-computed .a3m MSA files for Boltz-2 (first 5: {missing[:5]}). "
            "Run stage=prep_cpu or stage=msa_cpu on CPU BEFORE starting A100-80GB GPUs!"
        )
    return {
        "boltz2_ckpt_bytes": ckpt.stat().st_size,
        "mols_ready": True,
        "verified_unique_msas": len(checked_hashes),
        "n_rows": len(rows),
    }


def build_boltz2_predict_cmd(
    yaml_file: str | Path,
    out_dir: str | Path,
    cache_dir: str | Path,
    diffusion_samples: int = 5,
    msa_mode: str = "cpu_cached",
    seed: int = 42,
) -> list[str]:
    """Builds reproducible Boltz-2 CLI command (locked seed, mmcif output, local cache, optional MSA server)."""
    cmd = [
        "boltz", "predict", str(yaml_file),
        "--out_dir", str(out_dir),
        "--cache", str(cache_dir),
        "--model", "boltz2",
        "--accelerator", "gpu",
        "--devices", "1",
        "--diffusion_samples", str(diffusion_samples),
        "--recycling_steps", "3",
        "--sampling_steps", "200",
        "--seed", str(seed),
        "--output_format", "mmcif",
        "--override",
        "--num_workers", "2",
    ]
    if msa_mode != "cpu_cached":
        cmd.append("--use_msa_server")
    return cmd


def chunk_rows_for_boltz2(rows: list[dict], chunk_size: int = 10) -> list[list[dict]]:
    """Splits complex rows into mini-batches so Boltz-2 loads its 2.3GB checkpoint once per chunk."""
    size = max(1, int(chunk_size))
    return [rows[i : i + size] for i in range(0, len(rows), size)]


def find_boltz2_prediction_dir(out_dir: str | Path, complex_id: str) -> Path | None:
    """Locates the clean predictions/<complex_id> folder (excluding processed/ and lightning_logs/)."""
    root = Path(out_dir)
    for candidate in sorted(root.glob(f"boltz_results_*/predictions/{complex_id}")):
        if candidate.is_dir():
            return candidate
    direct = root / "predictions" / complex_id
    if direct.is_dir():
        return direct
    return None


# =====================================================================
# STAGE 1A (CPU, max_containers=1): OpenFold3 Weight Download
# =====================================================================
def _link_home_openfold3(target: Path) -> None:
    """Symlinks ~/.openfold3 -> /vol/weights/openfold3 so OpenFold3 never writes checkpoints to ephemeral /root."""
    home_of3 = Path.home() / ".openfold3"
    if home_of3.is_symlink():
        home_of3.unlink()
    elif home_of3.exists():
        shutil.rmtree(home_of3, ignore_errors=True)
    os.symlink(str(target), str(home_of3))


@app.function(
    image=openfold3_image,
    volumes={VOL_PATH: vol},
    timeout=3600,
    max_containers=1,
)
def setup_openfold3_weights():
    import importlib.metadata as ilm

    of3_ver = ilm.version("openfold3")
    if tuple(int(x) for x in of3_ver.split(".")[:2]) >= (0, 5):
        raise RuntimeError(
            f"OpenFold3 version {of3_ver} uses OpenBind-0 (cutoff 2025-06-30) which leaks >=2024-01-01! "
            "Pin openfold3<0.5.0 for 2021-09-30 cutoff."
        )

    vol.reload()
    target = Path(f"{VOL_PATH}/weights/openfold3")
    xdg_cache = target / ".cache"
    target.mkdir(parents=True, exist_ok=True)
    xdg_cache.mkdir(parents=True, exist_ok=True)
    _link_home_openfold3(target)

    existing_pts = [p for p in target.rglob("*.pt") if p.is_file() and p.stat().st_size >= 50_000_000]
    if existing_pts:
        files = list(target.rglob("*"))
        print(
            f"[SKIP] OpenFold3 {of3_ver} weights already committed on Volume "
            f"({len(files)} entries, {len(existing_pts)} .pt).",
            flush=True,
        )
        return {"model": "openfold3", "version": of3_ver, "entries": len(files), "skipped": True}

    env = {
        **os.environ,
        "OPENFOLD_CACHE": str(target),
        "OPENFOLD_CACHE_DIR": str(target),
        "XDG_CACHE_HOME": str(xdg_cache),
    }
    print("Running non-interactive setup_openfold on CPU...", flush=True)
    res = subprocess.run(
        ["setup_openfold", "--non-interactive"],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if res.stdout.strip():
        print("setup_openfold stdout:", res.stdout.strip()[-400:], flush=True)
    if res.returncode != 0 and res.stderr.strip():
        print("setup_openfold stderr:", res.stderr.strip()[-400:], flush=True)

    pt_files = list(target.rglob("*.pt"))
    if not pt_files:
        # Fallback 1: invoke OpenFold3's built-in parameter downloader if present
        dl_py = (
            "import inspect\n"
            "try:\n"
            "    from openfold3.entry_points import parameters as pmod\n"
            "    for fn_name in dir(pmod):\n"
            "        if 'download' in fn_name.lower():\n"
            "            fn = getattr(pmod, fn_name)\n"
            "            if callable(fn):\n"
            "                print('Calling', fn_name)\n"
            "                fn()\n"
            "                break\n"
            "except Exception as e:\n"
            "    print('param helper note:', e)\n"
        )
        subprocess.run(["python", "-c", dl_py], env=env, check=False)
        pt_files = list(target.rglob("*.pt"))

    if not pt_files:
        # Fallback 2: direct download of OpenFold3 preview-2 checkpoint (2021-09-30 cutoff) from AWS Open Data S3
        ckpt_dst = target / "of3-p2-155k.pt"
        s3_urls = (
            "https://openfold3-data.s3.amazonaws.com/openfold3-parameters/of3-p2-155k.pt",
            "https://openfold3-data.s3.us-east-1.amazonaws.com/openfold3-parameters/of3-p2-155k.pt",
            "https://openfold.s3.amazonaws.com/openfold3-parameters/of3-p2-155k.pt",
        )
        for url in s3_urls:
            print(f"Downloading OpenFold3 preview-2 weights from {url}...")
            dl_res = subprocess.run(
                ["curl", "-fSL", "--retry", "3", "-o", str(ckpt_dst), url],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if dl_res.returncode == 0 and ckpt_dst.exists() and ckpt_dst.stat().st_size > 50_000_000:
                break
            if ckpt_dst.exists():
                ckpt_dst.unlink()
        pt_files = list(target.rglob("*.pt"))

    if not pt_files:
        entries = [str(p.relative_to(target)) for p in target.rglob("*")]
        raise RuntimeError(f"OpenFold3 setup produced no .pt checkpoint files under {target}. Entries={entries[:20]}")

    manifest = {
        "model": "openfold3",
        "version": of3_ver,
        "cutoff": "2021-09-30",
        "checkpoints": [
            {"path": str(p.relative_to(target)), "bytes": p.stat().st_size}
            for p in pt_files
        ],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    vol.commit()
    files = list(target.rglob("*"))
    print(f"OpenFold3 {of3_ver} weights committed ({len(files)} entries, {len(pt_files)} .pt).")
    return {"model": "openfold3", "version": of3_ver, "entries": len(files)}


# =====================================================================
# STAGE 1B (CPU, max_containers=1): Unified Deduplicated MSA Pre-Computation
# =====================================================================
def _fetch_single_msa_from_colabfold(seq: str, max_retries: int = 5) -> str:
    """Fetches single-chain A3M from api.colabfold.com with polite retry/backoff."""
    import requests

    q_clean = seq.strip()
    query_fasta = f">101\n{q_clean}\n"
    last_err = ""
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                f"{MMSEQS2_API_URL}/ticket/msa",
                data={"q": query_fasta, "mode": "all"},
                timeout=30,
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"POST HTTP {resp.status_code}"
                time.sleep(min(60.0, 5.0 * (attempt + 1)))
                continue
            resp.raise_for_status()
            ticket = resp.json()
            tid = ticket["id"]
            status = ticket.get("status", "")
            poll_wait = 3.0
            while status in ("PENDING", "RUNNING", "UNKNOWN", ""):
                time.sleep(poll_wait)
                poll_wait = min(15.0, poll_wait * 1.4)
                st_resp = requests.get(f"{MMSEQS2_API_URL}/ticket/{tid}", timeout=30)
                if st_resp.status_code in (429, 500, 502, 503, 504):
                    continue
                st_resp.raise_for_status()
                status = st_resp.json().get("status", "")
            if status != "COMPLETE":
                last_err = f"MMseqs2 job {tid} status={status}"
                time.sleep(5.0 * (attempt + 1))
                continue

            dl = requests.get(f"{MMSEQS2_API_URL}/result/download/{tid}", timeout=120)
            dl.raise_for_status()
            merged_records: list[tuple[str, str]] = [("101", q_clean)]
            seen = {q_clean}
            with tarfile.open(fileobj=io.BytesIO(dl.content), mode="r:gz") as tf:
                a3m_members = sorted(
                    [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".a3m")],
                    key=lambda m: (0 if "uniref" in m.name else 1, m.name),
                )
                for m in a3m_members:
                    fobj = tf.extractfile(m)
                    if fobj is None:
                        continue
                    text = fobj.read().decode("utf-8", errors="replace")
                    for hdr, hseq in parse_a3m_records(text):
                        if hseq in seen:
                            continue
                        seen.add(hseq)
                        merged_records.append((hdr, hseq))
            if not merged_records:
                last_err = "Empty A3M archive"
                continue
            return "\n".join(f">{h}\n{s}" for h, s in merged_records) + "\n"
        except Exception as exc:
            last_err = str(exc)[:300]
            time.sleep(5.0 * (attempt + 1))
    raise RuntimeError(f"Failed MMseqs2 fetch after {max_retries} attempts: {last_err}")


@app.function(
    image=base_cpu_image,
    volumes={VOL_PATH: vol},
    secrets=[rclone_secret],
    timeout=14400,
    max_containers=1,
)
def fetch_and_prep_msa_cpu(
    rows: list[dict],
    sync_to_drive: bool = True,
    legacy_nim_dir: str = "02_predictions_v54_nim",
    legacy_root_folder_id: str = "1_IaH_lIJRPF2tfBz_8Z6fmfQKJRJD7Hb",
    max_consecutive_errors: int = 8,
):
    """
    Unified Single-MSA SSoT (`msa_cache/chains/{sha}.a3m`) shared across ALL 4 models:
      1. Pulls existing `msa_cache/chains/*.a3m` from Drive into `/vol/msa/chains/`
      2. Auto-imports & converts legacy NVIDIA NIM `_msa_cache/*.json` (Part A/B/C) +
         `msa_cache/nim/*.json` so previously fetched chains are NEVER re-queried
      3. Queries `api.colabfold.com` ONLY for genuinely missing chains, committing Volume and
         syncing `--ignore-existing` to Drive every 10 newly fetched chains (4h timeout).
    """
    t0 = time.time()
    vol.reload()
    chains_dir = Path(f"{VOL_PATH}/msa/chains")
    chains_dir.mkdir(parents=True, exist_ok=True)

    unique_seqs: dict[str, str] = {}
    for r in rows:
        for col in ("antigen_seq", "heavy_seq", "light_seq"):
            s = (r.get(col) or "").strip()
            if s:
                unique_seqs[seq_hash(s)] = s

    # Checkpoint Pull #1: Pull existing canonical chains/*.a3m from Drive
    if sync_to_drive and unique_seqs:
        conf_path = None
        try:
            conf_path, remote_root = _write_rclone_conf()
            subprocess.run(
                ["rclone", "copy", f"{remote_root}/msa_cache/chains", str(chains_dir), "--config", conf_path, "--ignore-existing"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        finally:
            _cleanup_rclone_conf(conf_path)

    ready_after_pull1 = sum(
        1 for h in unique_seqs if (chains_dir / f"{h}.a3m").exists() and (chains_dir / f"{h}.a3m").stat().st_size > 10
    )
    print(
        f"[MSA Pull #1] Unique chains={len(unique_seqs)} | Already cached on Volume/Drive={ready_after_pull1}",
        flush=True,
    )

    # Checkpoint Pull #2: Reuse existing NVIDIA NIM _msa_cache/*.json (Part A/B/C)
    reused_from_nim = 0
    missing_hashes = {
        h for h in unique_seqs if not (chains_dir / f"{h}.a3m").exists() or (chains_dir / f"{h}.a3m").stat().st_size <= 10
    }
    if missing_hashes and sync_to_drive:
        nim_import_dir = Path("/tmp/nim_msa_import")
        shutil.rmtree(nim_import_dir, ignore_errors=True)
        nim_import_dir.mkdir(parents=True, exist_ok=True)
        conf_path = None
        try:
            conf_path, remote_root = _write_rclone_conf()
            remote_name = remote_root.split(":", 1)[0]
            pull_cmds = [
                [
                    "rclone",
                    "copy",
                    f"{remote_root}/msa_cache/nim",
                    str(nim_import_dir),
                    "--config",
                    conf_path,
                    "--include",
                    "*.json",
                ]
            ]
            if legacy_nim_dir:
                leg_cmd = [
                    "rclone",
                    "copy",
                    f"{remote_name}:{legacy_nim_dir.strip('/')}/_msa_cache",
                    str(nim_import_dir),
                    "--config",
                    conf_path,
                    "--include",
                    "*.json",
                ]
                if legacy_root_folder_id:
                    leg_cmd.extend(["--drive-root-folder-id", legacy_root_folder_id])
                pull_cmds.append(leg_cmd)
            for cmd in pull_cmds:
                subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)

            for jp in nim_import_dir.rglob("*.json"):
                m = re.search(r"([0-9a-f]{16})\.json$", jp.name)
                if not m:
                    continue
                h = m.group(1)
                if h not in missing_hashes or (chains_dir / f"{h}.a3m").exists():
                    continue
                try:
                    data = json.loads(jp.read_text(encoding="utf-8"))
                    a3m_text = nim_msa_json_to_a3m(data, unique_seqs[h])
                    (chains_dir / f"{h}.a3m").write_text(a3m_text, encoding="utf-8")
                    reused_from_nim += 1
                    missing_hashes.discard(h)
                except Exception as exc:
                    print(f"[WARN] Skipped NIM MSA {jp.name}: {exc}", flush=True)

            if reused_from_nim > 0:
                vol.commit()
                subprocess.run(
                    ["rclone", "copy", str(chains_dir), f"{remote_root}/msa_cache/chains", "--config", conf_path, "--ignore-existing"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
        finally:
            _cleanup_rclone_conf(conf_path)
            shutil.rmtree(nim_import_dir, ignore_errors=True)

    print(
        f"[MSA Pull #2] Reused from NVIDIA NIM _msa_cache={reused_from_nim} | Remaining to fetch={len(missing_hashes)}",
        flush=True,
    )

    # Fetch ONLY genuinely missing chains from api.colabfold.com with incremental checkpoints
    to_fetch_total = len(missing_hashes)
    fetched = 0
    cached = 0
    consecutive_errors = 0
    failed: list[dict] = []
    for h, seq in unique_seqs.items():
        a3m_path = chains_dir / f"{h}.a3m"
        if a3m_path.exists() and a3m_path.stat().st_size > 10:
            cached += 1
            continue
        try:
            a3m_text = _fetch_single_msa_from_colabfold(seq)
            a3m_path.write_text(a3m_text, encoding="utf-8")
            fetched += 1
            consecutive_errors = 0
            if fetched % 5 == 0 or fetched == to_fetch_total:
                elapsed_min = (time.time() - t0) / 60.0
                print(
                    f"[MSA Progress] fetched={fetched}/{to_fetch_total} | cached={cached} | elapsed={elapsed_min:.1f}m",
                    flush=True,
                )
            time.sleep(2.5)  # Polite rate pacing for api.colabfold.com
        except Exception as exc:
            consecutive_errors += 1
            failed.append({"hash": h, "error": str(exc)[:300]})
            if consecutive_errors >= max_consecutive_errors:
                print(f"[Circuit Breaker] Stopping MSA fetch after {consecutive_errors} consecutive errors.", flush=True)
                break
            continue

        if fetched % 10 == 0:
            vol.commit()
            if sync_to_drive:
                conf_path = None
                try:
                    conf_path, remote_root = _write_rclone_conf()
                    subprocess.run(
                        [
                            "rclone",
                            "copy",
                            str(chains_dir),
                            f"{remote_root}/msa_cache/chains",
                            "--config",
                            conf_path,
                            "--ignore-existing",
                        ],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        check=False,
                    )
                finally:
                    _cleanup_rclone_conf(conf_path)
            print(
                f"[Checkpoint] Committed Volume + synced msa_cache/chains/ to Drive ({fetched}/{to_fetch_total} fetched).",
                flush=True,
            )

    # Final Checkpoint BEFORE raising on `failed` so zero fetched work is ever lost
    vol.commit()
    drive_synced = False
    if sync_to_drive and any(chains_dir.glob("*.a3m")):
        conf_path = None
        try:
            conf_path, remote_root = _write_rclone_conf()
            res = subprocess.run(
                ["rclone", "copy", str(chains_dir), f"{remote_root}/msa_cache/chains", "--config", conf_path, "--ignore-existing"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(f"rclone msa_cache/chains sync failed: {res.stderr.strip()[:300]}")
            drive_synced = True
        finally:
            _cleanup_rclone_conf(conf_path)

    if failed:
        raise RuntimeError(
            f"MSA CPU prep had {len(failed)} failures (checkpointed {cached + fetched} chains on Volume/Drive): {failed[:3]}"
        )

    return {
        "unique_chains": len(unique_seqs),
        "cached": cached,
        "reused_from_nim": reused_from_nim,
        "fetched": fetched,
        "drive_synced": drive_synced,
        "hashes": list(unique_seqs.keys()),
    }


@app.function(
    image=base_cpu_image,
    volumes={VOL_PATH: vol},
    secrets=[rclone_secret],
    timeout=600,
    max_containers=1,
)
def verify_openfold3_ready_cpu(rows: list[dict]) -> dict:
    """CPU Pre-Flight Gate ($0 GPU): auto-syncs Drive `msa_cache/chains/` if needed, then verifies weights & 100% MSAs."""
    vol.reload()
    chains_dir = Path(f"{VOL_PATH}/msa/chains")
    chains_dir.mkdir(parents=True, exist_ok=True)
    missing_local = any(
        not (chains_dir / f"{seq_hash((r.get(col) or '').strip())}.a3m").exists()
        for r in rows
        for col in ("antigen_seq", "heavy_seq", "light_seq")
        if (r.get(col) or "").strip()
    )
    if missing_local:
        conf_path = None
        try:
            conf_path, remote_root = _write_rclone_conf()
            subprocess.run(
                ["rclone", "copy", f"{remote_root}/msa_cache/chains", str(chains_dir), "--config", conf_path, "--ignore-existing"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            vol.commit()
        except Exception as exc:
            print(f"[WARN] Pre-flight Drive msa_cache/chains pull note: {exc}")
        finally:
            _cleanup_rclone_conf(conf_path)

    return check_openfold3_assets_on_disk(
        Path(f"{VOL_PATH}/weights/openfold3"),
        chains_dir,
        rows,
    )


# =====================================================================
# STAGE 2 (Pure-GPU A100-80GB): OpenFold3 (Read-only Volume)
# =====================================================================
@app.function(
    image=openfold3_image,
    gpu="A100-80GB",
    volumes={VOL_PATH: vol},
    secrets=[rclone_secret],
    timeout=1200,
    max_containers=2,
)
def run_openfold3_one(
    complex_id: str,
    row: dict,
    msa_mode: str = "cpu_cached",
    diffusion_samples: int = 5,
):
    if remote_exists(f"openfold3/{complex_id}/done.flag"):
        print(f"[SKIP OpenFold3] {complex_id} already synced.")
        return {"id": complex_id, "status": "skipped"}

    vol.reload()
    cache_dir = Path(f"{VOL_PATH}/weights/openfold3")
    pt_files = sorted(cache_dir.rglob("*.pt")) if cache_dir.exists() else []
    if not pt_files:
        raise RuntimeError("OpenFold3 weights missing in /vol/weights/openfold3. Run stage=prep_cpu first.")
    _link_home_openfold3(cache_dir)

    # Switch default eval kernel from DeepSpeed to cuEquivariance (no DeepSpeed build in image)
    try:
        import openfold3 as _of3

        for _mc in Path(_of3.__file__).parent.rglob("model_config.py"):
            _txt = _mc.read_text(encoding="utf-8")
            _patched = re.sub(r"(use_deepspeed_evo_attention.{0,3}:\s*)True", r"\g<1>False", _txt)
            _patched = re.sub(r"(use_cueq_triangle_kernels.{0,3}:\s*)False", r"\g<1>True", _patched)
            if _patched != _txt:
                _mc.write_text(_patched, encoding="utf-8")
    except Exception as _patch_exc:
        print(f"[WARN OpenFold3] model_config patch skipped: {_patch_exc}", flush=True)

    msa_stage_dir = Path(f"/tmp/openfold3_msas/{complex_id}")
    shutil.rmtree(msa_stage_dir, ignore_errors=True)
    main_msas: dict[str, list[str]] = {}
    if msa_mode == "cpu_cached":
        for cid, col in (("A", "antigen_seq"), ("H", "heavy_seq"), ("L", "light_seq")):
            seq = (row.get(col) or "").strip()
            if not seq:
                continue
            src_a3m = Path(f"{VOL_PATH}/msa/chains/{seq_hash(seq)}.a3m")
            if not src_a3m.exists():
                raise RuntimeError(f"Cached OpenFold3 MSA missing: {src_a3m}. Run stage=prep_cpu first.")
            chain_msa_dir = msa_stage_dir / cid
            chain_msa_dir.mkdir(parents=True, exist_ok=True)
            dst_a3m = chain_msa_dir / "colabfold_main.a3m"
            os.symlink(src_a3m, dst_a3m)
            main_msas[cid] = [str(dst_a3m)]

    query_json = build_openfold3_json(row, main_msas=main_msas if msa_mode == "cpu_cached" else None)

    out_dir = Path(f"/tmp/openfold3/{complex_id}")
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    qfile = out_dir / f"{complex_id}.json"
    qfile.write_text(query_json, encoding="utf-8")

    env = {
        **os.environ,
        "OPENFOLD_CACHE": str(cache_dir),
        "OPENFOLD_CACHE_DIR": str(cache_dir),
        "XDG_CACHE_HOME": str(cache_dir / ".cache"),
    }

    cmd = [
        "run_openfold", "predict",
        "--query_json", str(qfile),
        "--output_dir", str(out_dir),
        "--inference_ckpt_path", str(pt_files[0]),
        "--num_diffusion_samples", str(diffusion_samples),
        "--use_msa_server", "false" if msa_mode == "cpu_cached" else "true",
        "--use_templates", "false",
    ]

    try:
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1100)
        if res.returncode != 0:
            tail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-1500:]
            print(f"[FAIL OpenFold3] {complex_id} (exit {res.returncode}):\n{tail}", flush=True)
            raise RuntimeError(f"run_openfold exit {res.returncode}: {tail[-400:]}")
        valid = sync_to_remote(str(out_dir), f"openfold3/{complex_id}", model_name="openfold3")
        upload_done_flag(
            f"openfold3/{complex_id}",
            {
                "complex_id": complex_id,
                "model": "openfold3",
                "msa_mode": msa_mode,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "n_struct_files": len(valid),
                "total_bytes": sum(p.stat().st_size for p in valid),
            },
        )
        return {"id": complex_id, "status": "completed", "files": len(valid)}
    except Exception as exc:
        print(f"[FAIL OpenFold3] {complex_id}: {exc}", flush=True)
        return {"id": complex_id, "status": "failed", "error": str(exc)[-400:]}
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)
        shutil.rmtree(msa_stage_dir, ignore_errors=True)


# =====================================================================
# STAGE 1C (CPU, max_containers=1): Boltz-2 Weight & CCD Download ($0 GPU)
# =====================================================================
def _download_file_atomic(url: str, dest: Path, min_bytes: int = 1024) -> int:
    """Streams a file to dest.part and atomically renames on verified completion."""
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size >= min_bytes:
        return dest.stat().st_size
    part = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=(30, 600)) as r:
        r.raise_for_status()
        with open(part, "wb") as f:
            for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
    size = part.stat().st_size
    if size < min_bytes:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded {dest.name} too small ({size} bytes < {min_bytes})")
    os.replace(part, dest)
    return size


@app.function(
    image=base_cpu_image,
    volumes={VOL_PATH: vol},
    timeout=1800,
    max_containers=1,
)
def setup_boltz2_weights():
    """Downloads Boltz-2 structure weights + CCD mols/ cache on CPU ($0 GPU) to /vol/weights/boltz2."""
    vol.reload()
    target = Path(f"{VOL_PATH}/weights/boltz2")
    target.mkdir(parents=True, exist_ok=True)

    ckpt_path = target / "boltz2_conf.ckpt"
    ccd_path = target / "ccd.pkl"
    mols_tar = target / "mols.tar"
    mols_dir = target / "mols"

    ckpt_size = _download_file_atomic(
        "https://huggingface.co/boltz-community/boltz-2/resolve/main/boltz2_conf.ckpt",
        ckpt_path,
        min_bytes=1_000_000_000,
    )
    print(f"[Boltz-2 Weights] boltz2_conf.ckpt ready ({ckpt_size / 1e9:.2f} GB)", flush=True)

    ccd_size = _download_file_atomic(
        "https://huggingface.co/boltz-community/boltz-1/resolve/main/ccd.pkl",
        ccd_path,
        min_bytes=50_000_000,
    )
    print(f"[Boltz-2 Weights] ccd.pkl ready ({ccd_size / 1e6:.1f} MB)", flush=True)

    if not mols_dir.is_dir() or not any(mols_dir.iterdir()):
        tar_size = _download_file_atomic(
            "https://huggingface.co/boltz-community/boltz-2/resolve/main/mols.tar",
            mols_tar,
            min_bytes=500_000_000,
        )
        print(f"[Boltz-2 Weights] Extracting mols.tar ({tar_size / 1e9:.2f} GB)...", flush=True)
        with tarfile.open(mols_tar, "r:*") as tf:
            tf.extractall(path=target)
        mols_tar.unlink(missing_ok=True)

    if not mols_dir.is_dir() or not any(mols_dir.iterdir()):
        raise RuntimeError(f"Boltz-2 mols/ extraction failed under {mols_dir}")

    vol.commit()
    n_mols = sum(1 for _ in mols_dir.iterdir())
    print(f"[Boltz-2 Weights] Committed to Volume ({n_mols} entries in mols/).", flush=True)
    return {
        "status": "ready",
        "ckpt_bytes": ckpt_size,
        "ccd_bytes": ccd_size,
        "mols_entries": n_mols,
    }


@app.function(
    image=base_cpu_image,
    volumes={VOL_PATH: vol},
    secrets=[rclone_secret],
    timeout=600,
    max_containers=1,
)
def verify_boltz2_ready_cpu(rows: list[dict]) -> dict:
    """CPU Pre-Flight Gate ($0 GPU): auto-syncs Drive `msa_cache/chains/` if needed, then verifies Boltz-2 weights & 100% MSAs."""
    vol.reload()
    chains_dir = Path(f"{VOL_PATH}/msa/chains")
    chains_dir.mkdir(parents=True, exist_ok=True)
    missing_local = any(
        not (chains_dir / f"{seq_hash((r.get(col) or '').strip())}.a3m").exists()
        for r in rows
        for col in ("antigen_seq", "heavy_seq", "light_seq")
        if (r.get(col) or "").strip()
    )
    if missing_local:
        conf_path = None
        try:
            conf_path, remote_root = _write_rclone_conf()
            subprocess.run(
                ["rclone", "copy", f"{remote_root}/msa_cache/chains", str(chains_dir), "--config", conf_path, "--ignore-existing"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            vol.commit()
        except Exception as exc:
            print(f"[WARN] Boltz-2 pre-flight Drive msa_cache/chains pull note: {exc}")
        finally:
            _cleanup_rclone_conf(conf_path)

    return check_boltz2_assets_on_disk(
        Path(f"{VOL_PATH}/weights/boltz2"),
        chains_dir,
        rows,
    )


# =====================================================================
# STAGE 3 (Pure-GPU A100-80GB): Open-Weights Boltz-2 (Read-only Volume)
# =====================================================================
@app.function(
    image=boltz2_image,
    gpu="A100-80GB",
    volumes={VOL_PATH: vol},
    secrets=[rclone_secret],
    timeout=1200,
    max_containers=2,
)
def run_boltz2_one(
    complex_id: str,
    row: dict,
    msa_mode: str = "cpu_cached",
    diffusion_samples: int = 5,
):
    remote_subpath = f"boltz2_modal/{complex_id}"
    if remote_exists(f"{remote_subpath}/done.flag"):
        print(f"[SKIP Boltz-2] {complex_id} already synced.")
        return {"id": complex_id, "status": "skipped"}

    vol.reload()
    cache_dir = Path(f"{VOL_PATH}/weights/boltz2")
    if not (cache_dir / "boltz2_conf.ckpt").is_file() or not (cache_dir / "mols").is_dir():
        raise RuntimeError(
            "Boltz-2 weights missing in /vol/weights/boltz2. Run stage=setup_boltz2_weights first."
        )

    msa_stage_dir = Path(f"/tmp/boltz2_msas/{complex_id}")
    in_dir = Path(f"/tmp/boltz2_in/{complex_id}")
    out_dir = Path(f"/tmp/boltz2_out/{complex_id}")
    for d in (msa_stage_dir, in_dir, out_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    msa_paths: dict[str, str] = {}
    if msa_mode == "cpu_cached":
        for cid, col in (("A", "antigen_seq"), ("H", "heavy_seq"), ("L", "light_seq")):
            seq = (row.get(col) or "").strip()
            if not seq:
                continue
            src_a3m = Path(f"{VOL_PATH}/msa/chains/{seq_hash(seq)}.a3m")
            if not src_a3m.exists():
                raise RuntimeError(f"Cached Boltz-2 MSA missing: {src_a3m}. Run stage=prep_cpu first.")
            csv_text = a3m_to_boltz_csv(src_a3m.read_text(encoding="utf-8", errors="ignore"), seq, max_rows=4096)
            dst_csv = msa_stage_dir / f"{cid}.csv"
            dst_csv.write_text(csv_text, encoding="utf-8")
            msa_paths[cid] = str(dst_csv)

    yaml_text = build_boltz_yaml(row, msa_paths=msa_paths if msa_mode == "cpu_cached" else None)
    yaml_file = in_dir / f"{complex_id}.yaml"
    yaml_file.write_text(yaml_text, encoding="utf-8")

    env = {
        **os.environ,
        "BOLTZ_CACHE": str(cache_dir),
        "HF_HOME": "/tmp/hf_cache",
        "TORCH_HOME": "/tmp/torch_cache",
    }

    cmd = build_boltz2_predict_cmd(
        yaml_file=yaml_file,
        out_dir=out_dir,
        cache_dir=cache_dir,
        diffusion_samples=diffusion_samples,
        msa_mode=msa_mode,
        seed=42,
    )

    try:
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1100)
        if res.returncode != 0:
            tail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-1500:]
            print(f"[FAIL Boltz-2] {complex_id} (exit {res.returncode}):\n{tail}", flush=True)
            raise RuntimeError(f"boltz predict exit {res.returncode}: {tail[-400:]}")
        pred_dir = find_boltz2_prediction_dir(out_dir, complex_id) or out_dir
        valid = sync_to_remote(str(pred_dir), remote_subpath, model_name="boltz2")
        upload_done_flag(
            remote_subpath,
            {
                "complex_id": complex_id,
                "model": "boltz2_modal",
                "msa_mode": msa_mode,
                "seed": 42,
                "diffusion_samples": diffusion_samples,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "n_struct_files": len(valid),
                "total_bytes": sum(p.stat().st_size for p in valid),
            },
        )
        return {"id": complex_id, "status": "completed", "files": len(valid)}
    except Exception as exc:
        print(f"[FAIL Boltz-2] {complex_id}: {exc}", flush=True)
        return {"id": complex_id, "status": "failed", "error": str(exc)[-400:]}
    finally:
        for d in (msa_stage_dir, in_dir, out_dir):
            shutil.rmtree(d, ignore_errors=True)


@app.function(
    image=boltz2_image,
    gpu="A100-80GB",
    volumes={VOL_PATH: vol},
    secrets=[rclone_secret],
    timeout=2400,
    max_containers=2,
)
def run_boltz2_chunk(
    chunk_id: str,
    rows: list[dict],
    msa_mode: str = "cpu_cached",
    diffusion_samples: int = 5,
) -> list[dict]:
    """Runs a mini-batch of up to ~10 complexes in ONE boltz predict process (single 2.3GB weight load)
    and syncs ONLY predictions/<complex_id>/ (skipping processed/ and lightning_logs/) to Drive."""
    results: list[dict] = []
    pending_rows: list[dict] = []

    for row in rows:
        cid = row["complex_id"].strip()
        if remote_exists(f"boltz2_modal/{cid}/done.flag"):
            print(f"[SKIP Boltz-2] {cid} already synced.", flush=True)
            results.append({"id": cid, "status": "skipped"})
        else:
            pending_rows.append(row)

    if not pending_rows:
        return results

    vol.reload()
    cache_dir = Path(f"{VOL_PATH}/weights/boltz2")
    if not (cache_dir / "boltz2_conf.ckpt").is_file() or not (cache_dir / "mols").is_dir():
        raise RuntimeError(
            "Boltz-2 weights missing in /vol/weights/boltz2. Run stage=setup_boltz2_weights first."
        )

    msa_stage_dir = Path(f"/tmp/boltz2_msas/{chunk_id}")
    in_dir = Path(f"/tmp/boltz2_in/{chunk_id}")
    out_dir = Path(f"/tmp/boltz2_out/{chunk_id}")
    for d in (msa_stage_dir, in_dir, out_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    try:
        for row in pending_rows:
            cid = row["complex_id"].strip()
            msa_paths: dict[str, str] = {}
            if msa_mode == "cpu_cached":
                c_msa_dir = msa_stage_dir / cid
                c_msa_dir.mkdir(parents=True, exist_ok=True)
                for chain_id, col in (("A", "antigen_seq"), ("H", "heavy_seq"), ("L", "light_seq")):
                    seq = (row.get(col) or "").strip()
                    if not seq:
                        continue
                    src_a3m = Path(f"{VOL_PATH}/msa/chains/{seq_hash(seq)}.a3m")
                    if not src_a3m.exists():
                        raise RuntimeError(
                            f"Cached Boltz-2 MSA missing: {src_a3m}. Run stage=prep_cpu first."
                        )
                    csv_text = a3m_to_boltz_csv(
                        src_a3m.read_text(encoding="utf-8", errors="ignore"),
                        seq,
                        max_rows=4096,
                    )
                    dst_csv = c_msa_dir / f"{chain_id}.csv"
                    dst_csv.write_text(csv_text, encoding="utf-8")
                    msa_paths[chain_id] = str(dst_csv)

            yaml_text = build_boltz_yaml(row, msa_paths=msa_paths if msa_mode == "cpu_cached" else None)
            (in_dir / f"{cid}.yaml").write_text(yaml_text, encoding="utf-8")

        env = {
            **os.environ,
            "BOLTZ_CACHE": str(cache_dir),
            "HF_HOME": "/tmp/hf_cache",
            "TORCH_HOME": "/tmp/torch_cache",
        }
        cmd = build_boltz2_predict_cmd(
            yaml_file=in_dir,
            out_dir=out_dir,
            cache_dir=cache_dir,
            diffusion_samples=diffusion_samples,
            msa_mode=msa_mode,
            seed=42,
        )
        print(
            f"[START Boltz-2 Chunk {chunk_id}] {len(pending_rows)} complexes in 1 model load",
            flush=True,
        )
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=2100)
        cli_tail = ""
        if res.returncode != 0:
            cli_tail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-1500:]
            print(
                f"[WARN Boltz-2 Chunk {chunk_id}] exit {res.returncode} — checking partial predictions:\n{cli_tail}",
                flush=True,
            )

        for row in pending_rows:
            cid = row["complex_id"].strip()
            remote_subpath = f"boltz2_modal/{cid}"
            try:
                pred_dir = find_boltz2_prediction_dir(out_dir, cid)
                if pred_dir is None:
                    raise RuntimeError(
                        f"Missing predictions/{cid} (boltz exit {res.returncode}): {cli_tail[-300:]}"
                    )
                valid = sync_to_remote(str(pred_dir), remote_subpath, model_name="boltz2")
                upload_done_flag(
                    remote_subpath,
                    {
                        "complex_id": cid,
                        "model": "boltz2_modal",
                        "msa_mode": msa_mode,
                        "seed": 42,
                        "diffusion_samples": diffusion_samples,
                        "chunk_id": chunk_id,
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "n_struct_files": len(valid),
                        "total_bytes": sum(p.stat().st_size for p in valid),
                    },
                )
                print(f"[DONE Boltz-2] {cid} ({len(valid)} structs synced)", flush=True)
                results.append({"id": cid, "status": "completed", "files": len(valid)})
            except Exception as exc:
                print(f"[FAIL Boltz-2] {cid}: {exc}", flush=True)
                results.append({"id": cid, "status": "failed", "error": str(exc)[-400:]})
        return results
    finally:
        for d in (msa_stage_dir, in_dir, out_dir):
            shutil.rmtree(d, ignore_errors=True)


def load_rows_from_csv_spec(csv_path: str) -> list[dict]:
    """Loads one CSV, comma-separated CSVs, or 'ALL' (Tier 2 41 + Tier 1 130 = 171 complexes)."""
    spec = csv_path.strip()
    if spec.upper() == "ALL":
        paths = ["data/complexes_41.csv", "data/complexes_viral_150.csv"]
    elif "," in spec:
        paths = [p.strip() for p in spec.split(",") if p.strip()]
    else:
        paths = [spec]

    rows: list[dict] = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    return rows


# =====================================================================
# LOCAL ENTRYPOINT (triggered by GitHub Actions or local CLI)
# =====================================================================
@app.local_entrypoint()
def main(
    stage: str = "prep_cpu",
    msa_mode: str = "cpu_cached",
    start_idx: int = 0,
    limit: int = 200,
    diffusion_samples: int = 5,
    csv_path: str = "data/complexes_41.csv",
):
    if stage == "setup_boltz2_weights":
        b2_res = setup_boltz2_weights.remote()
        print(json.dumps({"boltz2_weights": b2_res}, indent=2))
        return

    if stage in ("prep_cpu", "setup_weights"):
        weight_res = setup_openfold3_weights.remote()
        if stage == "setup_weights":
            print(json.dumps({"weights": weight_res}, indent=2))
            return

    all_rows = load_rows_from_csv_spec(csv_path)
    rows = all_rows[start_idx : start_idx + limit]
    if not rows:
        raise ValueError(
            f"No rows found in {csv_path} for start_idx={start_idx}, limit={limit} (total={len(all_rows)})"
        )

    print(f"Running stage={stage} csv={csv_path} on slice [{start_idx}:{start_idx + len(rows)}] / {len(all_rows)}", flush=True)

    if stage in ("prep_cpu", "msa_cpu"):
        msa_summary = fetch_and_prep_msa_cpu.remote(rows, sync_to_drive=True)
        print(json.dumps({"msa_cpu": msa_summary}, indent=2))
        return

    if stage == "openfold3":
        if msa_mode == "cpu_cached":
            preflight = verify_openfold3_ready_cpu.remote(rows)
            print("CPU Pre-Flight OK:", json.dumps(preflight))
        jobs = [(r["complex_id"].strip(), r, msa_mode, diffusion_samples) for r in rows]
        results = list(run_openfold3_one.starmap(jobs))
    elif stage == "boltz2":
        if msa_mode == "cpu_cached":
            preflight = verify_boltz2_ready_cpu.remote(rows)
            print("Boltz-2 CPU Pre-Flight OK:", json.dumps(preflight))
        chunks = chunk_rows_for_boltz2(rows, chunk_size=10)
        chunk_jobs = [
            (f"b2_s{start_idx}_c{idx}", chunk, msa_mode, diffusion_samples)
            for idx, chunk in enumerate(chunks)
        ]
        print(
            f"Dispatching {len(rows)} Boltz-2 complexes as {len(chunk_jobs)} mini-batch chunk(s) "
            f"(up to 10/chunk, max_containers=2)",
            flush=True,
        )
        results = [item for chunk_res in run_boltz2_chunk.starmap(chunk_jobs) for item in chunk_res]
    else:
        raise ValueError(
            f"Unknown stage: {stage}. Modal handles prep_cpu, setup_weights, setup_boltz2_weights, "
            "msa_cpu, openfold3, boltz2."
        )

    print(json.dumps(results, indent=2))
    failed = [r for r in results if r.get("status") == "failed"]
    if failed:
        raise SystemExit(f"Stage '{stage}' had {len(failed)}/{len(results)} failed complexes.")