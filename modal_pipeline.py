"""
Ab-Ag 4-Model Strict 1-Platform-1-Model Consensus Pipeline (v2.4 — Zero-Wait GPU Gates)

Compute Allocation (1 Platform = 1 Model):
  1. NVIDIA BioNeMo NIM (1,000 free credits, GitHub Actions CPU):
       - 100% Boltz-2 (`scripts/run_boltz2_nim_csv.py`)
  2. Modal (GitHub Actions, $30/mo x 2):
       - `prep_cpu` ($0 GPU): Downloads OpenFold3 (<0.5.0) weights, pre-computes deduplicated
         chain MSAs once on CPU, converts to OpenFold3 `.a3m`, Chai-1 `.aligned.pqt`, and
         ColabFold multimer `.a3m`, and syncs ALL caches to Drive `msa_cache/`.
       - `openfold3` (A100-80GB): Pure GPU only! Pre-flight CPU check verifies 100% of
         weights + MSAs exist on Volume BEFORE spawning any A100-80GB container.
  3. Lightning AI Studio ($25 M1 + $15 M2 @ $2.71/hr):
       - 100% Chai-1 (`scripts/lightning_gpu_companion.py`): `--mode prep_cpu` on CPU Studio
         ($0 GPU) -> `--mode fold` on GPU Studio (pure GPU, zero downloads/MSA waits).
  4. Google Colab Pro (200 CU/mo + free CPU):
       - 100% AF2-Multimer v3 (`scripts/colab_a100_companion.py`): `--mode prep_cpu` (free CPU)
         -> `--mode fold --strict_cached_msa --num_relax 1` on A100 -> `--mode audit` & `--mode analyze`.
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
    .apt_install("rclone", "curl", "git", "wget", "kalign", "build-essential")
    .pip_install("openfold3[cuequivariance]>=0.4.0,<0.5.0")
)

# Used ONLY on CPU (`build_chai1_pqt_cpu`) to pre-generate Chai-1 .aligned.pqt for Lightning AI
chai1_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("rclone", "git", "kalign", "libxrender1", "libxext6")
    .pip_install("chai_lab>=0.6.0,<1.0.0", "pyarrow")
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
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        out_lines.append(f"-1,{cleaned}")
        if len(out_lines) - 1 >= max_rows:
            break
    return "\n".join(out_lines) + "\n"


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
    vol.reload()
    target = Path(f"{VOL_PATH}/weights/openfold3")
    xdg_cache = target / ".cache"
    target.mkdir(parents=True, exist_ok=True)
    xdg_cache.mkdir(parents=True, exist_ok=True)
    _link_home_openfold3(target)

    env = {
        **os.environ,
        "OPENFOLD_CACHE": str(target),
        "OPENFOLD_CACHE_DIR": str(target),
        "XDG_CACHE_HOME": str(xdg_cache),
    }
    print("Running non-interactive setup_openfold on CPU...")
    res = subprocess.run(
        ["setup_openfold", "--non-interactive", "--skip-biotite-ccd-update"],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if res.returncode != 0:
        print("setup_openfold (--skip-biotite-ccd-update) stderr:", res.stderr.strip()[-400:])
        res2 = subprocess.run(
            ["setup_openfold", "--non-interactive"],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        print("setup_openfold stdout:", res2.stdout.strip()[-400:])
        if res2.returncode != 0:
            print("setup_openfold stderr:", res2.stderr.strip()[-400:])

    import importlib.metadata as ilm

    of3_ver = ilm.version("openfold3")
    if tuple(int(x) for x in of3_ver.split(".")[:2]) >= (0, 5):
        raise RuntimeError(
            f"OpenFold3 version {of3_ver} uses OpenBind-0 (cutoff 2025-06-30) which leaks >=2024-01-01! "
            "Pin openfold3<0.5.0 for 2021-09-30 cutoff."
        )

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
    timeout=3600,
    max_containers=1,
)
def fetch_and_prep_msa_cpu(rows: list[dict], sync_colab_to_drive: bool = True):
    """
    Pre-computes deduplicated per-chain MSAs once on cheap CPU ($0 GPU):
      - /vol/msa/chains/{h}.a3m            (OpenFold3 on Modal)
      - /vol/msa/colabfold/{cid}/{cid}.a3m (Colab Pro AF2-Multimer v3)
    Syncs both folders to Drive `msa_cache/` when `sync_colab_to_drive=True`.
    """
    vol.reload()
    chains_dir = Path(f"{VOL_PATH}/msa/chains")
    colab_dir = Path(f"{VOL_PATH}/msa/colabfold")
    for d in (chains_dir, colab_dir):
        d.mkdir(parents=True, exist_ok=True)

    unique_seqs: dict[str, str] = {}
    for r in rows:
        for col in ("antigen_seq", "heavy_seq", "light_seq"):
            s = (r.get(col) or "").strip()
            if s:
                unique_seqs[seq_hash(s)] = s

    fetched = 0
    cached = 0
    failed: list[dict] = []
    for idx, (h, seq) in enumerate(unique_seqs.items(), start=1):
        a3m_path = chains_dir / f"{h}.a3m"
        if a3m_path.exists() and a3m_path.stat().st_size > 10:
            cached += 1
        else:
            try:
                a3m_text = _fetch_single_msa_from_colabfold(seq)
                a3m_path.write_text(a3m_text, encoding="utf-8")
                fetched += 1
                time.sleep(2.0)  # Polite rate pacing for api.colabfold.com
            except Exception as exc:
                failed.append({"hash": h, "error": str(exc)[:300]})
                continue
        if fetched > 0 and idx % 10 == 0:
            vol.commit()

    cf_ready = 0
    for r in rows:
        cid = r["complex_id"].strip()
        cseqs = [r["antigen_seq"].strip(), r["heavy_seq"].strip()]
        light = (r.get("light_seq") or "").strip()
        if light:
            cseqs.append(light)
        a3m_paths = [chains_dir / f"{seq_hash(s)}.a3m" for s in cseqs]
        if not all(p.exists() for p in a3m_paths):
            continue
        out_cdir = colab_dir / cid
        out_cdir.mkdir(parents=True, exist_ok=True)
        out_a3m = out_cdir / f"{cid}.a3m"
        if not out_a3m.exists():
            chain_texts = [p.read_text(encoding="utf-8") for p in a3m_paths]
            out_a3m.write_text(assemble_colabfold_multimer_a3m(cseqs, chain_texts), encoding="utf-8")
        cf_ready += 1

    vol.commit()

    drive_synced = False
    if sync_colab_to_drive and unique_seqs:
        conf_path = None
        try:
            conf_path, remote_root = _write_rclone_conf()
            for src_dir, rel_dst in (
                (colab_dir, "msa_cache/colabfold"),
                (chains_dir, "msa_cache/chains"),
            ):
                res = subprocess.run(
                    ["rclone", "copy", str(src_dir), f"{remote_root}/{rel_dst}", "--config", conf_path],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
                if res.returncode != 0:
                    raise RuntimeError(f"rclone {rel_dst} sync failed: {res.stderr.strip()[:300]}")
            drive_synced = True
        finally:
            _cleanup_rclone_conf(conf_path)

    if failed:
        raise RuntimeError(f"MSA CPU prep had {len(failed)} failures: {failed[:3]}")

    return {
        "unique_chains": len(unique_seqs),
        "fetched": fetched,
        "cached": cached,
        "colabfold_multimer_a3m": cf_ready,
        "drive_synced": drive_synced,
        "hashes": list(unique_seqs.keys()),
    }


@app.function(
    image=chai1_image,
    volumes={VOL_PATH: vol},
    secrets=[rclone_secret],
    timeout=3600,
    max_containers=1,
)
def build_chai1_pqt_cpu(seq_hashes: list[str], sync_to_drive: bool = True):
    """Converts cached per-chain .a3m files into Chai-1 <hash>.aligned.pqt on CPU and syncs to Drive for Lightning AI."""
    vol.reload()
    chains_dir = Path(f"{VOL_PATH}/msa/chains")
    chai_msa_dir = Path(f"{VOL_PATH}/msa/chai1")
    chai_msa_dir.mkdir(parents=True, exist_ok=True)

    converted = 0
    skipped = 0
    for h in seq_hashes:
        marker = chai_msa_dir / f".done_{h}"
        if marker.exists():
            skipped += 1
            continue
        src_a3m = chains_dir / f"{h}.a3m"
        if not src_a3m.exists():
            raise RuntimeError(f"Missing chain A3M {src_a3m} for Chai-1 conversion")
        tmp_in = Path(f"/tmp/chai_a3m_{h}")
        tmp_out = Path(f"/tmp/chai_pqt_{h}")
        shutil.rmtree(tmp_in, ignore_errors=True)
        shutil.rmtree(tmp_out, ignore_errors=True)
        tmp_in.mkdir(parents=True, exist_ok=True)
        tmp_out.mkdir(parents=True, exist_ok=True)
        try:
            # Standard database filename recognized by chai-lab a3m-to-pqt
            shutil.copy2(src_a3m, tmp_in / "uniref90_hits.a3m")
            res_pqt = subprocess.run(
                ["chai-lab", "a3m-to-pqt", str(tmp_in), "--output-directory", str(tmp_out)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if res_pqt.returncode != 0:
                res_pqt = subprocess.run(
                    ["chai-lab", "a3m-to-pqt", str(tmp_in)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
            pqt_hits = list(tmp_out.glob("*.aligned.pqt")) + list(tmp_in.glob("*.aligned.pqt"))
            if not pqt_hits:
                raise RuntimeError(
                    f"chai-lab a3m-to-pqt produced no .aligned.pqt for {h}: "
                    f"exit={res_pqt.returncode} stderr={res_pqt.stderr.strip()[-300:]}"
                )
            for pqt in pqt_hits:
                shutil.copy2(pqt, chai_msa_dir / pqt.name)
            marker.write_text("ok", encoding="utf-8")
            converted += 1
        finally:
            shutil.rmtree(tmp_in, ignore_errors=True)
            shutil.rmtree(tmp_out, ignore_errors=True)

    vol.commit()

    drive_synced = False
    if sync_to_drive and any(chai_msa_dir.glob("*.aligned.pqt")):
        conf_path = None
        try:
            conf_path, remote_root = _write_rclone_conf()
            res = subprocess.run(
                [
                    "rclone",
                    "copy",
                    str(chai_msa_dir),
                    f"{remote_root}/msa_cache/chai1",
                    "--config",
                    conf_path,
                    "--exclude",
                    ".done_*",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(f"rclone msa_cache/chai1 sync failed: {res.stderr.strip()[:300]}")
            drive_synced = True
        finally:
            _cleanup_rclone_conf(conf_path)

    return {"chai1_pqt_converted": converted, "skipped": skipped, "drive_synced": drive_synced}


@app.function(
    image=base_cpu_image,
    volumes={VOL_PATH: vol},
    timeout=600,
    max_containers=1,
)
def verify_openfold3_ready_cpu(rows: list[dict]) -> dict:
    """CPU Pre-Flight Gate ($0 GPU): ensures weights & 100% of MSAs are cached before A100-80GB turns on."""
    vol.reload()
    return check_openfold3_assets_on_disk(
        Path(f"{VOL_PATH}/weights/openfold3"),
        Path(f"{VOL_PATH}/msa/chains"),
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

    main_msas: dict[str, list[str]] = {}
    if msa_mode == "cpu_cached":
        for cid, col in (("A", "antigen_seq"), ("H", "heavy_seq"), ("L", "light_seq")):
            seq = (row.get(col) or "").strip()
            if not seq:
                continue
            p = Path(f"{VOL_PATH}/msa/chains/{seq_hash(seq)}.a3m")
            if not p.exists():
                raise RuntimeError(f"Cached OpenFold3 MSA missing: {p}. Run stage=prep_cpu first.")
            main_msas[cid] = [str(p)]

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
        subprocess.run(cmd, env=env, check=True, timeout=1100)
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
        print(f"[FAIL OpenFold3] {complex_id}: {exc}")
        return {"id": complex_id, "status": "failed", "error": str(exc)[:400]}
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


# =====================================================================
# LOCAL ENTRYPOINT (triggered by GitHub Actions or local CLI)
# =====================================================================
@app.local_entrypoint()
def main(
    stage: str = "prep_cpu",
    msa_mode: str = "cpu_cached",
    start_idx: int = 0,
    limit: int = 20,
    diffusion_samples: int = 5,
    csv_path: str = "data/complexes_41.csv",
):
    if stage in ("prep_cpu", "setup_weights"):
        weight_res = setup_openfold3_weights.remote()
        if stage == "setup_weights":
            print(json.dumps({"weights": weight_res}, indent=2))
            return

    with open(csv_path, encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    rows = all_rows[start_idx : start_idx + limit]
    if not rows:
        raise ValueError(
            f"No rows found in {csv_path} for start_idx={start_idx}, limit={limit} (total={len(all_rows)})"
        )

    print(f"Running stage={stage} on slice [{start_idx}:{start_idx + len(rows)}] / {len(all_rows)}")

    if stage in ("prep_cpu", "msa_cpu"):
        msa_summary = fetch_and_prep_msa_cpu.remote(rows, sync_colab_to_drive=True)
        chai_pqt = build_chai1_pqt_cpu.remote(msa_summary["hashes"], sync_to_drive=True)
        print(json.dumps({"msa_cpu": msa_summary, "chai1_pqt": chai_pqt}, indent=2))
        return

    if stage == "openfold3":
        if msa_mode == "cpu_cached":
            preflight = verify_openfold3_ready_cpu.remote(rows)
            print("CPU Pre-Flight OK:", json.dumps(preflight))
        jobs = [(r["complex_id"].strip(), r, msa_mode, diffusion_samples) for r in rows]
        results = list(run_openfold3_one.starmap(jobs))
    else:
        raise ValueError(
            f"Unknown stage: {stage}. Modal handles prep_cpu, setup_weights, msa_cpu, openfold3. "
            "(Boltz-2 runs on NVIDIA NIM; Chai-1 runs on Lightning AI; AF2 runs on Colab Pro)."
        )

    print(json.dumps(results, indent=2))
    failed = [r for r in results if r.get("status") == "failed"]
    if failed:
        raise SystemExit(f"Stage '{stage}' had {len(failed)}/{len(results)} failed complexes.")
