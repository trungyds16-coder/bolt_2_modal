"""
Ab-Ag 4-Model Multi-Month Consensus Pipeline on Modal (v2.1 — Production Hardened)
Models (100% Commercial-Clean):
  1. Boltz-2 (MIT) on L40S 48GB
  2. OpenFold3 (Apache 2.0) on A100-80GB
  3. ColabFold / AlphaFold2-Multimer v3 + AMBER/OpenMM relax (MIT / Apache 2.0 + CC BY 4.0) on A100-40GB
  4. Chai-1 (Apache 2.0) on L40S 48GB

Multi-Month & Storage Split:
  - GitHub: code + complexes CSV (<1 MB)
  - Modal Volume: pre-populated weights + pre-computed CPU MSA cache (read-only on GPU workers)
  - Google Drive / Cloudflare R2 (via rclone): outputs + atomic done.flag checkpoints
  - Sliced execution via --start-idx + --limit (Month 1 / Month 2 resume across Modal & Colab Pro)
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import modal

APP_NAME = "ab-ag-consensus"
VOL_NAME = "ab-ag-weights-and-msa"
VOL_PATH = "/vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
rclone_secret = modal.Secret.from_name("rclone-config")

# --- Isolated Images per model to prevent CUDA/PyTorch/JAX dependency conflicts ---
base_cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("rclone", "curl", "tar", "git")
    .pip_install("huggingface_hub", "requests", "pyyaml")
)

boltz_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("rclone", "git", "build-essential")
    .pip_install("boltz[cuda]", "pyyaml")
)

openfold3_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("rclone", "git", "wget", "kalign")
    .pip_install("openfold3")
)

colabfold_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("rclone", "wget", "git", "kalign", "hhsuite")
    .pip_install(
        "colabfold[alphafold-minus-jax]",
        "jax[cuda12]",
        "openmm[cuda12]",
        "pdbfixer",
    )
)

chai1_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("rclone", "git", "kalign")
    .pip_install("chai_lab", "huggingface_hub")
)


# =====================================================================
# RCLONE & ATOMIC CHECKPOINT HELPERS (no secret leakage, no false done.flag)
# =====================================================================
def _write_rclone_conf() -> tuple[str, str]:
    """Writes RCLONE_CONF_TEXT to a restricted temp file (0600)."""
    fd, conf_path = tempfile.mkstemp(prefix="rclone_", suffix=".conf")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(os.environ["RCLONE_CONF_TEXT"])
        os.chmod(conf_path, 0o600)
    except Exception:
        _cleanup_rclone_conf(conf_path)
        raise
    remote_root = os.environ.get("RCLONE_REMOTE", "gdrive:AbAg_Consensus_42").rstrip("/")
    return conf_path, remote_root


def _cleanup_rclone_conf(conf_path: str | None) -> None:
    if conf_path and os.path.exists(conf_path):
        try:
            os.remove(conf_path)
        except OSError:
            pass


def remote_exists(rel_path: str) -> bool:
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
        return res.returncode == 0 and bool(res.stdout.strip())
    finally:
        _cleanup_rclone_conf(conf_path)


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


def sync_to_remote(local_dir: str, rel_subpath: str) -> list[Path]:
    """Validates outputs and uploads directory contents (without done.flag) to remote."""
    valid_files = validate_struct_outputs(local_dir)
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
    """
    Uploads done.flag ONLY AFTER sync_to_remote() has succeeded.
    Guarantees OOM/timeout/upload errors never leave a false checkpoint.
    """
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
# INPUT CONVERTERS (CSV row -> Boltz-2 YAML / OpenFold3 JSON / ColabFold FASTA)
# =====================================================================
def _is_truthy(val: object) -> bool:
    return str(val or "").strip().lower() in {"1", "true", "yes", "y"}


def build_boltz_yaml(row: dict, msa_paths: dict[str, str] | None = None) -> str:
    """
    Builds Boltz-2 YAML input:
      - Chain A: Antigen, Chain H: Heavy/VHH, optional Chain L: Light
      - Optional precomputed MSA (.a3m) per chain via msa_paths={'A': ..., 'H': ..., 'L': ...}
      - Optional N343 core-fucosylated chitobiose glycan (NAG-NAG-FUC) when glycan_n343=true
    """
    msa_paths = msa_paths or {}
    lines = ["version: 1", "sequences:"]

    chains = [("A", row["antigen_seq"].strip()), ("H", row["heavy_seq"].strip())]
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
        # Core-fucosylated chitobiose at RBD N343 (1-based index 11 in 197-aa RBD_333_529)
        for gid, ccd in [("G1", "NAG"), ("G2", "NAG"), ("G3", "FUC")]:
            lines.append("  - ligand:")
            lines.append(f"      id: {gid}")
            lines.append(f"      ccd: {ccd}")
        lines.append("constraints:")
        for a1, a2 in [
            ("[A, 11, ND2]", "[G1, 1, C1]"),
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
    """
    Builds ColabFold multimer FASTA with colon-separated chains (A:H or A:H:L).
    Note: ColabFold outputs sequential PDB chain IDs (A, B, C) and does not model glycans;
    analyze_consensus.py maps B->H and C->L automatically.
    """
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


# =====================================================================
# STAGE 1 (CPU, max_containers=1): One-time weight download / restore
# =====================================================================
@app.function(
    image=boltz_image,
    volumes={VOL_PATH: vol},
    secrets=[rclone_secret],
    timeout=3600,
    max_containers=1,
)
def setup_boltz2_weights(boltz_drive_tar: str = ""):
    vol.reload()
    target = Path(f"{VOL_PATH}/weights/boltz2")
    target.mkdir(parents=True, exist_ok=True)

    if boltz_drive_tar:
        conf_path = None
        tar_dst = "/tmp/boltz2_weights_cache.tar"
        try:
            conf_path, _ = _write_rclone_conf()
            print(f"Downloading cached Boltz-2 tar from {boltz_drive_tar}...")
            subprocess.run(["rclone", "copyto", boltz_drive_tar, tar_dst, "--config", conf_path], check=True)
            subprocess.run(["tar", "-xf", tar_dst, "-C", str(target)], check=True)
        finally:
            _cleanup_rclone_conf(conf_path)
            if os.path.exists(tar_dst):
                os.remove(tar_dst)
    else:
        print("Downloading Boltz-2 weights + CCD dictionary into /vol/weights/boltz2 on CPU...")
        py_cmd = (
            "from pathlib import Path; "
            "from boltz.main import download_boltz2; "
            f"download_boltz2(Path('{target}'))"
        )
        subprocess.run(["python", "-c", py_cmd], check=True)

    vol.commit()
    files = list(target.rglob("*"))
    print(f"Boltz-2 weights committed ({len(files)} entries).")
    return {"model": "boltz2", "entries": len(files)}


@app.function(
    image=openfold3_image,
    volumes={VOL_PATH: vol},
    timeout=3600,
    max_containers=1,
)
def setup_openfold3_weights():
    vol.reload()
    target = Path(f"{VOL_PATH}/weights/openfold3")
    target.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "OPENFOLD_CACHE": str(target),
        "OPENFOLD_CACHE_DIR": str(target),
    }
    print("Running non-interactive setup_openfold on CPU...")
    subprocess.run(["setup_openfold", "--non-interactive"], env=env, check=True)
    vol.commit()
    files = list(target.rglob("*"))
    print(f"OpenFold3 weights committed ({len(files)} entries).")
    return {"model": "openfold3", "entries": len(files)}


@app.function(
    image=colabfold_image,
    volumes={VOL_PATH: vol},
    timeout=3600,
    max_containers=1,
)
def setup_colabfold_weights():
    vol.reload()
    target = Path(f"{VOL_PATH}/weights/colabfold")
    target.mkdir(parents=True, exist_ok=True)
    print("Downloading AlphaFold2-Multimer v3 params into /vol/weights/colabfold on CPU...")
    py_cmd = (
        "from pathlib import Path; "
        "from colabfold.download import download_alphafold_params; "
        f"download_alphafold_params('alphafold2_multimer_v3', Path('{target}'))"
    )
    subprocess.run(["python", "-c", py_cmd], check=True)
    vol.commit()
    files = list(target.rglob("*"))
    print(f"ColabFold weights committed ({len(files)} entries).")
    return {"model": "colabfold", "entries": len(files)}


@app.function(
    image=chai1_image,
    volumes={VOL_PATH: vol},
    timeout=3600,
    max_containers=1,
)
def setup_chai1_weights():
    vol.reload()
    target = Path(f"{VOL_PATH}/weights/chai1")
    target.mkdir(parents=True, exist_ok=True)
    print("Pre-fetching Chai-1 weights from HuggingFace (chaidiscovery/chai-1) on CPU...")
    py_cmd = (
        "from huggingface_hub import snapshot_download; "
        f"snapshot_download(repo_id='chaidiscovery/chai-1', local_dir='{target}')"
    )
    subprocess.run(["python", "-c", py_cmd], check=True)
    vol.commit()
    files = list(target.rglob("*"))
    print(f"Chai-1 weights committed ({len(files)} entries).")
    return {"model": "chai1", "entries": len(files)}


# =====================================================================
# STAGE 2 (CPU, max_containers=1): Polite MSA Pre-computation
# =====================================================================
@app.function(
    image=colabfold_image,
    volumes={VOL_PATH: vol},
    timeout=3600,
    max_containers=1,
)
def fetch_colabfold_msa_batch(jobs: list[tuple[str, str]]):
    """Pre-computes ColabFold paired+unpaired .a3m files on cheap CPU (zero GPU idle burn)."""
    vol.reload()
    msa_root = Path(f"{VOL_PATH}/msa/colabfold")
    msa_root.mkdir(parents=True, exist_ok=True)
    summary = []

    for cid, fasta_text in jobs:
        out_dir = msa_root / cid
        out_dir.mkdir(parents=True, exist_ok=True)
        existing = list(out_dir.glob("*.a3m"))
        if existing:
            summary.append({"id": cid, "status": "cached", "a3m": str(existing[0])})
            continue

        fasta_file = Path(f"/tmp/{cid}.fasta")
        fasta_file.write_text(fasta_text, encoding="utf-8")
        last_err = None
        for attempt in range(1, 4):
            res = subprocess.run(
                ["colabfold_batch", "--msa-only", str(fasta_file), str(out_dir)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            a3ms = list(out_dir.glob("*.a3m"))
            if res.returncode == 0 and a3ms:
                summary.append({"id": cid, "status": "fetched", "a3m": str(a3ms[0])})
                last_err = None
                break
            last_err = res.stderr.strip()[-400:] or res.stdout.strip()[-400:]
            time.sleep(5 * attempt)

        if last_err is not None:
            summary.append({"id": cid, "status": "failed", "error": last_err})
        time.sleep(2.0)  # Polite pacing against public MMseqs2 server

    vol.commit()
    return summary


# =====================================================================
# STAGE 3A (GPU L40S 48GB): Boltz-2 (Read-only Volume, NO vol.commit())
# =====================================================================
@app.function(
    image=boltz_image,
    gpu="L40S",
    volumes={VOL_PATH: vol},
    secrets=[rclone_secret],
    timeout=1800,
    max_containers=3,
)
def run_boltz2_one(
    complex_id: str,
    yaml_text: str,
    diffusion_samples: int = 5,
    recycling_steps: int = 3,
):
    if remote_exists(f"boltz2/{complex_id}/done.flag"):
        print(f"[SKIP Boltz-2] {complex_id} already synced.")
        return {"id": complex_id, "status": "skipped"}

    vol.reload()
    cache_dir = Path(f"{VOL_PATH}/weights/boltz2")
    if not cache_dir.exists() or not any(cache_dir.iterdir()):
        raise RuntimeError("Boltz-2 weights not found in /vol/weights/boltz2. Run stage=setup_weights first.")

    out_dir = Path(f"/tmp/boltz2/{complex_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_file = out_dir / f"{complex_id}.yaml"
    yaml_file.write_text(yaml_text, encoding="utf-8")

    try:
        subprocess.run(
            [
                "boltz", "predict", str(yaml_file),
                "--out_dir", str(out_dir),
                "--cache", str(cache_dir),
                "--model", "boltz2",
                "--output_format", "mmcif",
                "--recycling_steps", str(recycling_steps),
                "--diffusion_samples", str(diffusion_samples),
                "--use_potentials",
                "--use_msa_server",
            ],
            check=True,
        )
        valid = sync_to_remote(str(out_dir), f"boltz2/{complex_id}")
        upload_done_flag(
            f"boltz2/{complex_id}",
            {
                "complex_id": complex_id,
                "model": "boltz2",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "n_struct_files": len(valid),
                "total_bytes": sum(p.stat().st_size for p in valid),
            },
        )
        return {"id": complex_id, "status": "completed", "files": len(valid)}
    except Exception as exc:
        print(f"[FAIL Boltz-2] {complex_id}: {exc}")
        return {"id": complex_id, "status": "failed", "error": str(exc)[:400]}


# =====================================================================
# STAGE 3B (GPU A100-80GB): OpenFold3 (Read-only Volume, NO vol.commit())
# =====================================================================
@app.function(
    image=openfold3_image,
    gpu="A100-80GB",
    volumes={VOL_PATH: vol},
    secrets=[rclone_secret],
    timeout=2400,
    max_containers=2,
)
def run_openfold3_one(
    complex_id: str,
    query_json: str,
    diffusion_samples: int = 5,
):
    if remote_exists(f"openfold3/{complex_id}/done.flag"):
        print(f"[SKIP OpenFold3] {complex_id} already synced.")
        return {"id": complex_id, "status": "skipped"}

    vol.reload()
    cache_dir = Path(f"{VOL_PATH}/weights/openfold3")
    if not cache_dir.exists() or not any(cache_dir.iterdir()):
        raise RuntimeError(
            "OpenFold3 weights missing in /vol/weights/openfold3. Run stage=setup_weights model_filter=openfold3 first."
        )

    out_dir = Path(f"/tmp/openfold3/{complex_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    qfile = out_dir / f"{complex_id}.json"
    qfile.write_text(query_json, encoding="utf-8")

    env = {
        **os.environ,
        "OPENFOLD_CACHE": str(cache_dir),
        "OPENFOLD_CACHE_DIR": str(cache_dir),
    }

    try:
        subprocess.run(
            [
                "run_openfold", "predict",
                "--query_json", str(qfile),
                "--output_dir", str(out_dir),
                "--num_diffusion_samples", str(diffusion_samples),
                "--use_msa_server", "true",
            ],
            env=env,
            check=True,
        )
        valid = sync_to_remote(str(out_dir), f"openfold3/{complex_id}")
        upload_done_flag(
            f"openfold3/{complex_id}",
            {
                "complex_id": complex_id,
                "model": "openfold3",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "n_struct_files": len(valid),
                "total_bytes": sum(p.stat().st_size for p in valid),
            },
        )
        return {"id": complex_id, "status": "completed", "files": len(valid)}
    except Exception as exc:
        print(f"[FAIL OpenFold3] {complex_id}: {exc}")
        return {"id": complex_id, "status": "failed", "error": str(exc)[:400]}


# =====================================================================
# STAGE 3C (GPU A100-40GB): ColabFold (AF2-Multimer v3 + GPU AMBER relax)
# =====================================================================
@app.function(
    image=colabfold_image,
    gpu="A100-40GB",
    volumes={VOL_PATH: vol},
    secrets=[rclone_secret],
    timeout=2400,
    max_containers=3,
)
def run_colabfold_one(
    complex_id: str,
    fasta_text: str,
    msa_mode: str = "cpu_cached",
):
    if remote_exists(f"colabfold/{complex_id}/done.flag"):
        print(f"[SKIP ColabFold] {complex_id} already synced.")
        return {"id": complex_id, "status": "skipped"}

    # Fail-fast check: abort immediately if JAX fell back to CPU
    import jax

    backend = jax.default_backend()
    if backend != "gpu":
        raise RuntimeError(f"JAX backend is '{backend}', expected 'gpu'. Check jax[cuda12] install.")

    vol.reload()
    weights_dir = Path(f"{VOL_PATH}/weights/colabfold")
    if not weights_dir.exists() or not any(weights_dir.iterdir()):
        raise RuntimeError(
            "ColabFold weights missing in /vol/weights/colabfold. Run stage=setup_weights model_filter=colabfold first."
        )

    out_dir = Path(f"/tmp/colabfold/{complex_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cached_a3ms = sorted(Path(f"{VOL_PATH}/msa/colabfold/{complex_id}").glob("*.a3m"))
    if msa_mode == "cpu_cached" and cached_a3ms:
        input_path = cached_a3ms[0].parent
        print(f"[ColabFold {complex_id}] Using pre-computed CPU MSA cache: {input_path}")
    else:
        fasta_file = out_dir / f"{complex_id}.fasta"
        fasta_file.write_text(fasta_text, encoding="utf-8")
        input_path = fasta_file

    try:
        subprocess.run(
            [
                "colabfold_batch", str(input_path), str(out_dir),
                "--model-type", "alphafold2_multimer_v3",
                "--data", str(weights_dir),
                "--num-recycle", "3",
                "--amber",
                "--use-gpu-relax",
            ],
            check=True,
        )
        valid = sync_to_remote(str(out_dir), f"colabfold/{complex_id}")
        upload_done_flag(
            f"colabfold/{complex_id}",
            {
                "complex_id": complex_id,
                "model": "colabfold",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "n_struct_files": len(valid),
                "total_bytes": sum(p.stat().st_size for p in valid),
            },
        )
        return {"id": complex_id, "status": "completed", "files": len(valid)}
    except Exception as exc:
        print(f"[FAIL ColabFold] {complex_id}: {exc}")
        return {"id": complex_id, "status": "failed", "error": str(exc)[:400]}


# =====================================================================
# STAGE 3D (GPU L40S 48GB): Chai-1 (Apache 2.0, Read-only Volume)
# =====================================================================
@app.function(
    image=chai1_image,
    gpu="L40S",
    volumes={VOL_PATH: vol},
    secrets=[rclone_secret],
    timeout=1800,
    max_containers=3,
)
def run_chai1_one(complex_id: str, chai_fasta: str):
    if remote_exists(f"chai1/{complex_id}/done.flag"):
        print(f"[SKIP Chai-1] {complex_id} already synced.")
        return {"id": complex_id, "status": "skipped"}

    vol.reload()
    weights_dir = Path(f"{VOL_PATH}/weights/chai1")
    weights_dir.mkdir(parents=True, exist_ok=True)

    out_dir = Path(f"/tmp/chai1/{complex_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    fasta_file = out_dir / f"{complex_id}.fasta"
    fasta_file.write_text(chai_fasta, encoding="utf-8")

    env = {**os.environ, "CHAI_DOWNLOADS_DIR": str(weights_dir)}

    try:
        subprocess.run(
            ["chai-lab", "fold", str(fasta_file), str(out_dir), "--use-msa-server"],
            env=env,
            check=True,
        )
        valid = sync_to_remote(str(out_dir), f"chai1/{complex_id}")
        upload_done_flag(
            f"chai1/{complex_id}",
            {
                "complex_id": complex_id,
                "model": "chai1",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "n_struct_files": len(valid),
                "total_bytes": sum(p.stat().st_size for p in valid),
            },
        )
        return {"id": complex_id, "status": "completed", "files": len(valid)}
    except Exception as exc:
        print(f"[FAIL Chai-1] {complex_id}: {exc}")
        return {"id": complex_id, "status": "failed", "error": str(exc)[:400]}


# =====================================================================
# LOCAL ENTRYPOINT (triggered by GitHub Actions or local CLI)
# =====================================================================
@app.local_entrypoint()
def main(
    stage: str = "boltz2",
    model_filter: str = "boltz2",
    msa_mode: str = "cpu_cached",
    start_idx: int = 0,
    limit: int = 1,
    diffusion_samples: int = 5,
    recycling_steps: int = 3,
    csv_path: str = "data/complexes_41.csv",
    boltz_drive_tar: str = "",
):
    if stage == "setup_weights":
        results = []
        if model_filter in ("boltz2", "all"):
            results.append(setup_boltz2_weights.remote(boltz_drive_tar=boltz_drive_tar))
        if model_filter in ("openfold3", "all"):
            results.append(setup_openfold3_weights.remote())
        if model_filter in ("colabfold", "all"):
            results.append(setup_colabfold_weights.remote())
        if model_filter in ("chai1", "all"):
            results.append(setup_chai1_weights.remote())
        print(json.dumps(results, indent=2))
        return

    with open(csv_path, encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    rows = all_rows[start_idx : start_idx + limit]
    if not rows:
        raise ValueError(
            f"No rows found in {csv_path} for start_idx={start_idx}, limit={limit} (total={len(all_rows)})"
        )

    print(f"Running stage={stage} on slice [{start_idx}:{start_idx + len(rows)}] / {len(all_rows)}")

    if stage == "msa_cpu":
        if model_filter in ("colabfold", "all"):
            cf_jobs = [(r["complex_id"].strip(), build_colabfold_fasta(r)) for r in rows]
            res = fetch_colabfold_msa_batch.remote(cf_jobs)
            print(json.dumps({"colabfold_msa": res}, indent=2))
        else:
            print(
                f"Note: msa_cpu currently caches ColabFold .a3m on CPU; "
                f"Boltz-2/OpenFold3/Chai-1 reuse server MSAs or custom paths."
            )
        return

    if stage == "boltz2":
        jobs = [
            (r["complex_id"].strip(), build_boltz_yaml(r), diffusion_samples, recycling_steps)
            for r in rows
        ]
        results = list(run_boltz2_one.starmap(jobs))
    elif stage == "openfold3":
        jobs = [
            (r["complex_id"].strip(), build_openfold3_json(r), diffusion_samples)
            for r in rows
        ]
        results = list(run_openfold3_one.starmap(jobs))
    elif stage == "colabfold":
        jobs = [(r["complex_id"].strip(), build_colabfold_fasta(r), msa_mode) for r in rows]
        results = list(run_colabfold_one.starmap(jobs))
    elif stage == "chai1":
        jobs = [(r["complex_id"].strip(), build_chai1_fasta(r)) for r in rows]
        results = list(run_chai1_one.starmap(jobs))
    else:
        raise ValueError(
            f"Unknown stage: {stage}. Use setup_weights, msa_cpu, boltz2, openfold3, colabfold, or chai1."
        )

    print(json.dumps(results, indent=2))
