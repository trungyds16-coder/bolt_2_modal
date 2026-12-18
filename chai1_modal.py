"""
Chai-1 Modal v3.2 Pipeline (3-Tier CPU-Prep -> GPU-Only Inference -> CPU-Sync)
==============================================================================
Drop-in module for `trungyds16-coder/bolt_2_modal` with the same CLI / GitHub
Actions interface as `modal_pipeline.py` (`--csv-path`, `--start`, `--limit`,
`--num-trunk-recycles`, `--num-diffn-timesteps`, `--seed`, `--gpu`,
`--workers-per-gpu`, `--containers`).

Reuses existing Modal/GitHub infrastructure with ZERO extra setup:
  - Modal Secret: `rclone-config` (supports raw INI, base64-encoded, or \n-escaped)
  - Modal Volume: `ab-ag-weights-and-msa` (reuses `/vol/msa/chains/` directly)
  - GitHub Secrets: `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`
"""

from __future__ import annotations

import base64
import configparser
import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import modal

APP_NAME = "chai1-abag-consensus-v3"
VOLUME_NAME = "ab-ag-weights-and-msa"      # Matches modal_pipeline.py
RCLONE_SECRET_NAME = "rclone-config"       # Matches modal_pipeline.py

DEFAULT_MSA_CHAINS_FOLDER_ID = "1imrCA2JeWx8Bp9i2yZ67x4jhStF8zL6e"
DEFAULT_CHAI1_OUT_FOLDER_ID = "1Gze8r1_kWWSz8wjG9UTXLcR1UEXu_ljb"
LOCKED_NUM_SAMPLES = 5  # Chai-1 run_inference always generates 5 models (idx 0..4)

VOL_PATH = Path("/vol")
WEIGHTS_DIR = VOL_PATH / "chai1_weights"
MSA_A3M_DIR = VOL_PATH / "msa" / "chains"  # Matches modal_pipeline.py canonical cache
MSA_PQT_DIR = VOL_PATH / "chai1_msa_pqt"
OUT_STAGE_DIR = VOL_PATH / "chai1_out"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Pin pyarrow==17.0.0 + fastparquet to match chai_lab==0.6.1 (numpy~=1.21, pandas~=2.1)
# and smoke-test parquet read/write at image build time ($0 GPU).
cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "unzip", "rclone", "libxrender1", "libxext6")
    .pip_install("chai_lab>=0.6.0,<1.0.0", "pyarrow==17.0.0", "fastparquet")
    .run_commands(
        "python -c \"import chai_lab, pandas as pd, pyarrow; "
        "df=pd.DataFrame({'a':[1]}); df.to_parquet('/tmp/_t.pqt'); "
        "assert len(pd.read_parquet('/tmp/_t.pqt'))==1; print('CPU parquet OK')\""
    )
)

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "wget", "kalign", "libxrender1", "libxext6")
    .pip_install(
        "torch==2.5.1",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install("chai_lab>=0.6.0,<1.0.0", "pyarrow==17.0.0", "fastparquet")
    .run_commands(
        "python -c \"import torch, chai_lab, pandas as pd, pyarrow; "
        "df=pd.DataFrame({'a':[1]}); df.to_parquet('/tmp/_t.pqt'); "
        "assert len(pd.read_parquet('/tmp/_t.pqt'))==1; print('GPU parquet OK')\""
    )
)


def decode_rclone_conf(raw_conf: str) -> tuple[str, str, list[str]]:
    """Parses raw, base64-encoded, or \n-escaped rclone INI config (matches modal_pipeline.py)."""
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
    drive_secs = [
        s for s in sections if cp.get(s, "type", fallback="").strip().lower() == "drive"
    ]
    detected = drive_secs[0] if drive_secs else sections[0]
    return txt.rstrip() + "\n", detected, sections


def _setup_rclone_conf() -> tuple[str, str]:
    """Writes decoded RCLONE_CONF_TEXT/RCLONE_CONF to 0600 temp file and returns (conf_path, remote_name)."""
    raw = (
        os.environ.get("RCLONE_CONF_TEXT")
        or os.environ.get("RCLONE_CONF")
        or ""
    ).strip()
    if not raw:
        raise RuntimeError(
            f"Missing RCLONE_CONF_TEXT / RCLONE_CONF in Modal secret '{RCLONE_SECRET_NAME}'."
        )
    conf_txt, detected_remote, sections = decode_rclone_conf(raw)

    fd, conf_path = tempfile.mkstemp(prefix="rclone_", suffix=".conf")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(conf_txt)
        os.chmod(conf_path, 0o600)
    except Exception:
        _cleanup_rclone_conf(conf_path)
        raise

    raw_remote = os.environ.get("RCLONE_REMOTE", "").strip()
    env_remote = raw_remote.split(":", 1)[0].strip() if raw_remote else ""
    remote = env_remote if (env_remote and env_remote in sections) else detected_remote
    return conf_path, remote


def _cleanup_rclone_conf(conf_path: str | None) -> None:
    if conf_path and os.path.exists(conf_path):
        try:
            os.remove(conf_path)
        except OSError:
            pass


def _run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return proc


def _sha256_full(seq: str) -> str:
    return hashlib.sha256(seq.strip().upper().encode("utf-8")).hexdigest()


def _sha256_16(seq: str) -> str:
    return _sha256_full(seq)[:16]


def _convert_a3m_to_pqt_official(h16: str, src_a3m: Path, out_dir: Path) -> bool:
    """
    Convert canonical `{h16}.a3m` to Chai-1 `.aligned.pqt` using official `chai-lab a3m-to-pqt`
    (100% identical to `scripts/lightning_gpu_companion.py`).
    """
    marker = out_dir / f".done_{h16}"
    if marker.exists():
        return False

    tmp_in = Path(f"/tmp/modal_chai_a3m_{h16}")
    tmp_out = Path(f"/tmp/modal_chai_pqt_{h16}")
    shutil.rmtree(tmp_in, ignore_errors=True)
    shutil.rmtree(tmp_out, ignore_errors=True)
    tmp_in.mkdir(parents=True, exist_ok=True)
    tmp_out.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(src_a3m, tmp_in / "uniref90_hits.a3m")
        res = subprocess.run(
            ["chai-lab", "a3m-to-pqt", str(tmp_in), "--output-directory", str(tmp_out)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if res.returncode != 0:
            res = subprocess.run(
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
                f"chai-lab a3m-to-pqt produced no .aligned.pqt for {h16}: "
                f"exit={res.returncode} stderr={res.stderr.strip()[-400:]}"
            )
        for pqt in pqt_hits:
            shutil.copy2(pqt, out_dir / pqt.name)
        marker.write_text("ok\n", encoding="utf-8")
        return True
    finally:
        shutil.rmtree(tmp_in, ignore_errors=True)
        shutil.rmtree(tmp_out, ignore_errors=True)


def _load_complexes_from_csv(csv_paths: list[Path]) -> list[dict[str, Any]]:
    """Parse `data/complexes_41.csv` / `data/complexes_viral_150.csv`."""
    complexes: list[dict[str, Any]] = []
    seen: set[str] = set()

    for path in csv_paths:
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            cols = [c.strip() for c in (reader.fieldnames or [])]
            for row in reader:
                cid = (
                    row.get("complex_id")
                    or row.get("id")
                    or row.get("name")
                    or row.get("pdb_id")
                    or ""
                ).strip()
                if not cid or cid in seen:
                    continue

                seqs: list[str] = []
                if "sequences" in cols and row.get("sequences"):
                    raw = row["sequences"].strip()
                    sep = ":" if ":" in raw else (";" if ";" in raw else ",")
                    seqs = [s.strip().upper() for s in raw.split(sep) if s.strip()]
                else:
                    for key in (
                        "antigen_seq",
                        "heavy_seq",
                        "light_seq",
                        "antigen",
                        "heavy",
                        "light",
                        "chain_a",
                        "chain_b",
                        "chain_c",
                    ):
                        val = (row.get(key) or "").strip().upper()
                        if val and val.isalpha():
                            seqs.append(val)

                if not seqs:
                    raise ValueError(
                        f"Could not extract protein sequences for {cid} in {path}. "
                        f"Available columns: {cols}"
                    )

                seen.add(cid)
                complexes.append(
                    {
                        "complex_id": cid,
                        "sequences": seqs,
                        "total_aa": sum(len(s) for s in seqs),
                        "source_csv": path.name,
                    }
                )
    return complexes


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    timeout=3600,
    volumes={str(VOL_PATH): volume},
    secrets=[modal.Secret.from_name(RCLONE_SECRET_NAME)],
)
def prepare_chai1_cpu(
    complexes: list[dict[str, Any]],
    msa_folder_id: str = DEFAULT_MSA_CHAINS_FOLDER_ID,
    out_folder_id: str = DEFAULT_CHAI1_OUT_FOLDER_ID,
) -> dict[str, Any]:
    """
    Stage 1 (CPU-Only, $0 GPU):
    - Skip all complexes that already have `done.flag` in Drive `chai1/` or Modal Volume.
    - Reuse canonical `.a3m` chains in `/vol/msa/chains/`, pull any missing from Drive.
    - Convert `.a3m -> .aligned.pqt` via official `chai-lab a3m-to-pqt` and pre-download
      Chai-1 + ESM-2 weights on CPU.
    """
    t0 = time.time()
    conf_path = None
    try:
        conf_path, remote = _setup_rclone_conf()
        print(f"[CPU Pre-Flight] Using rclone remote '{remote}:' | Checking Drive chai1/...", flush=True)
        proc = _run_cmd(
            [
                "rclone",
                "lsf",
                f"{remote}:",
                "--config",
                conf_path,
                "--drive-root-folder-id",
                out_folder_id,
                "-R",
                "--files-only",
                "--include",
                "done.flag",
            ]
        )
        done_on_drive: set[str] = set()
        for line in proc.stdout.splitlines():
            line = line.strip().strip("/")
            if line.endswith("/done.flag"):
                done_on_drive.add(line.split("/", 1)[0])

        done_on_vol: set[str] = set()
        if OUT_STAGE_DIR.exists():
            for p in OUT_STAGE_DIR.glob("*/done.flag"):
                done_on_vol.add(p.parent.name)

        done_all = done_on_drive | done_on_vol
        pending = [c for c in complexes if c["complex_id"] not in done_all]

        print(
            f"[CPU Pre-Flight] Slice={len(complexes)} | Done(Drive)={len(done_on_drive)} "
            f"| Done(Vol)={len(done_on_vol)} | Pending={len(pending)}",
            flush=True,
        )
        if pending:
            print(
                "[CPU Pre-Flight] Running IDs: "
                + ", ".join(f"{c['complex_id']}({c['total_aa']}aa)" for c in pending),
                flush=True,
            )

        if not pending:
            return {
                "pending": [],
                "done_drive": len(done_on_drive),
                "done_vol": len(done_on_vol),
                "elapsed_s": round(time.time() - t0, 1),
            }

        needed_chains: dict[str, str] = {}
        for c in pending:
            for seq in c["sequences"]:
                needed_chains[_sha256_16(seq)] = seq

        MSA_A3M_DIR.mkdir(parents=True, exist_ok=True)
        MSA_PQT_DIR.mkdir(parents=True, exist_ok=True)
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

        missing_a3m = [
            h for h in needed_chains if not (MSA_A3M_DIR / f"{h}.a3m").exists()
        ]
        if missing_a3m:
            print(
                f"[CPU Pre-Flight] Pulling {len(missing_a3m)} missing .a3m chains from Drive...",
                flush=True,
            )
            _run_cmd(
                [
                    "rclone",
                    "copy",
                    f"{remote}:",
                    str(MSA_A3M_DIR),
                    "--config",
                    conf_path,
                    "--drive-root-folder-id",
                    msa_folder_id,
                    "--include",
                    "*.a3m",
                    "--ignore-existing",
                    "--transfers",
                    "8",
                    "--checkers",
                    "16",
                ]
            )

        still_missing = [
            h for h in needed_chains if not (MSA_A3M_DIR / f"{h}.a3m").exists()
        ]
        if still_missing:
            raise RuntimeError(
                f"[PRE-FLIGHT GATE FAILED] Missing {len(still_missing)} .a3m chains: "
                f"{still_missing[:10]}"
            )

        converted = 0
        for h16 in needed_chains:
            if _convert_a3m_to_pqt_official(h16, MSA_A3M_DIR / f"{h16}.a3m", MSA_PQT_DIR):
                converted += 1
        print(
            f"[CPU Pre-Flight] MSA parquet ready (official chai-lab a3m-to-pqt): "
            f"{len(needed_chains)} chains ({converted} newly converted).",
            flush=True,
        )

        os.environ["CHAI_DOWNLOADS_DIR"] = str(WEIGHTS_DIR)
        os.environ["TORCH_HOME"] = str(WEIGHTS_DIR / "torch")
        os.environ["HF_HOME"] = str(WEIGHTS_DIR / "hf")
        marker = WEIGHTS_DIR / ".weights_ready_v2"
        if not marker.exists():
            print("[CPU Pre-Flight] Caching Chai-1 & ESM-2 weights on CPU...", flush=True)
            try:
                import chai_lab.utils.paths as paths

                for comp in (
                    "models_v2/feature_embedding.pt",
                    "models_v2/token_embedder.pt",
                    "models_v2/trunk.pt",
                    "models_v2/diffusion_module.pt",
                    "models_v2/confidence_head.pt",
                    "models_v2/bond_loss_input_proj.pt",
                ):
                    paths.chai1_component(comp)
                paths.cached_conformers.get_path()
                if hasattr(paths, "esm_traced_model"):
                    paths.esm_traced_model.get_path()
                else:
                    from chai_lab.data.features.generators.esm import _load_esm_model

                    _load_esm_model()
                marker.write_text("ok\n", encoding="utf-8")
                print("[CPU Pre-Flight] All Chai-1 + ESM-2 weights cached.", flush=True)
            except Exception as exc:
                print(
                    f"[CPU Pre-Flight] Note: selective prefetch skipped ({exc}); "
                    "Chai-1 will cache into /vol/chai1_weights on first run.",
                    flush=True,
                )

        volume.commit()
        return {
            "pending": pending,
            "done_drive": len(done_on_drive),
            "done_vol": len(done_on_vol),
            "elapsed_s": round(time.time() - t0, 1),
        }
    finally:
        _cleanup_rclone_conf(conf_path)


def _run_single_chai1_worker(
    task: dict[str, Any],
    num_trunk_recycles: int,
    num_diffn_timesteps: int,
    seed: int,
) -> dict[str, Any]:
    import torch
    from chai_lab.chai1 import run_inference

    os.environ["CHAI_DOWNLOADS_DIR"] = str(WEIGHTS_DIR)
    os.environ["TORCH_HOME"] = str(WEIGHTS_DIR / "torch")
    os.environ["HF_HOME"] = str(WEIGHTS_DIR / "hf")

    cid = task["complex_id"]
    seqs = task["sequences"]
    total_aa = task["total_aa"]

    out_dir = OUT_STAGE_DIR / cid
    done_flag = out_dir / "done.flag"
    if done_flag.exists():
        return {"complex_id": cid, "status": "skipped", "elapsed_s": 0.0}

    work_dir = Path(f"/tmp/chai1_work_{cid}_{os.getpid()}")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    fasta_path = work_dir / f"{cid}.fasta"
    with fasta_path.open("w", encoding="utf-8") as f:
        for idx, seq in enumerate(seqs):
            f.write(f">protein|name=chain_{idx}\n{seq}\n")

    pred_dir = work_dir / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[GPU Worker {os.getpid()}] START {cid} ({total_aa} aa)", flush=True)

    run_inference(
        fasta_file=fasta_path,
        output_dir=pred_dir,
        msa_directory=MSA_PQT_DIR,
        num_trunk_recycles=num_trunk_recycles,
        num_diffn_timesteps=num_diffn_timesteps,
        seed=seed,
        device=torch.device("cuda:0"),
        use_esm_embeddings=True,
        use_msa_server=False,
        use_templates_server=False,
    )

    cifs = sorted(pred_dir.glob("pred.model_idx_*.cif"))
    scores = sorted(pred_dir.glob("scores.model_idx_*.npz"))
    if len(cifs) < LOCKED_NUM_SAMPLES or len(scores) < LOCKED_NUM_SAMPLES:
        raise RuntimeError(
            f"Incomplete Chai-1 outputs for {cid}: "
            f"{len(cifs)} CIFs, {len(scores)} score files"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    for fp in cifs + scores:
        shutil.copy2(fp, out_dir / fp.name)
    for extra in pred_dir.glob("*.pdf"):
        shutil.copy2(extra, out_dir / extra.name)

    elapsed = round(time.time() - t0, 2)
    meta = {
        "complex_id": cid,
        "total_aa": total_aa,
        "elapsed_s": elapsed,
        "platform": "modal",
        "gpu": torch.cuda.get_device_name(0),
        "num_trunk_recycles": num_trunk_recycles,
        "num_diffn_timesteps": num_diffn_timesteps,
        "seed": seed,
        "num_samples": len(cifs),
    }
    (out_dir / "done.flag").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    shutil.rmtree(work_dir, ignore_errors=True)
    torch.cuda.empty_cache()

    print(
        f"[GPU Worker {os.getpid()}] DONE  {cid} ({total_aa} aa) in {elapsed:.1f}s",
        flush=True,
    )
    return {"complex_id": cid, "status": "ok", "elapsed_s": elapsed, "total_aa": total_aa}


@app.function(
    image=gpu_image,
    gpu="A100-80GB",
    cpu=8,
    memory=65536,
    timeout=7200,
    max_containers=2,
    volumes={str(VOL_PATH): volume},
)
def run_chai1_gpu_a100_80(
    chunk: list[dict[str, Any]],
    workers_per_gpu: int = 2,
    num_trunk_recycles: int = 3,
    num_diffn_timesteps: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    return _execute_gpu_chunk(
        chunk, workers_per_gpu, num_trunk_recycles, num_diffn_timesteps, seed
    )


@app.function(
    image=gpu_image,
    gpu="A100-40GB",
    cpu=8,
    memory=49152,
    timeout=7200,
    max_containers=2,
    volumes={str(VOL_PATH): volume},
)
def run_chai1_gpu_a100_40(
    chunk: list[dict[str, Any]],
    workers_per_gpu: int = 1,
    num_trunk_recycles: int = 3,
    num_diffn_timesteps: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    return _execute_gpu_chunk(
        chunk, workers_per_gpu, num_trunk_recycles, num_diffn_timesteps, seed
    )


def _execute_gpu_chunk(
    chunk: list[dict[str, Any]],
    workers_per_gpu: int,
    num_trunk_recycles: int,
    num_diffn_timesteps: int,
    seed: int,
) -> dict[str, Any]:
    import multiprocessing as mp

    volume.reload()
    OUT_STAGE_DIR.mkdir(parents=True, exist_ok=True)
    t_wall = time.time()
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    if workers_per_gpu <= 1 or len(chunk) <= 1:
        for task in chunk:
            try:
                results.append(
                    _run_single_chai1_worker(
                        task, num_trunk_recycles, num_diffn_timesteps, seed
                    )
                )
                volume.commit()
            except Exception as exc:
                errors.append({"complex_id": task["complex_id"], "error": str(exc)})
                print(f"[GPU ERROR] {task['complex_id']}: {exc}", flush=True)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers_per_gpu, mp_context=ctx) as ex:
            fut_map = {
                ex.submit(
                    _run_single_chai1_worker,
                    t,
                    num_trunk_recycles,
                    num_diffn_timesteps,
                    seed,
                ): t
                for t in chunk
            }
            for fut in as_completed(fut_map):
                t = fut_map[fut]
                try:
                    results.append(fut.result())
                    volume.commit()
                except Exception as exc:
                    errors.append({"complex_id": t["complex_id"], "error": str(exc)})
                    print(f"[GPU ERROR] {t['complex_id']}: {exc}", flush=True)

    volume.commit()
    return {
        "ok": len(results),
        "failed": len(errors),
        "wall_s": round(time.time() - t_wall, 1),
        "results": results,
        "errors": errors,
    }


@app.function(
    image=cpu_image,
    cpu=4,
    memory=4096,
    timeout=3600,
    volumes={str(VOL_PATH): volume},
    secrets=[modal.Secret.from_name(RCLONE_SECRET_NAME)],
)
def sync_outputs_cpu(
    out_folder_id: str = DEFAULT_CHAI1_OUT_FOLDER_ID,
) -> dict[str, Any]:
    """Stage 3 (CPU-Only, $0 GPU): Upload all completed Chai-1 folders from Volume to Drive."""
    volume.reload()
    t0 = time.time()
    conf_path = None
    try:
        conf_path, remote = _setup_rclone_conf()
        ready_dirs = [p.parent for p in OUT_STAGE_DIR.glob("*/done.flag")]
        print(
            f"[CPU Sync] Uploading {len(ready_dirs)} completed complexes to Drive chai1/...",
            flush=True,
        )
        if ready_dirs:
            _run_cmd(
                [
                    "rclone",
                    "copy",
                    str(OUT_STAGE_DIR),
                    f"{remote}:",
                    "--config",
                    conf_path,
                    "--drive-root-folder-id",
                    out_folder_id,
                    "--ignore-existing",
                    "--transfers",
                    "8",
                    "--checkers",
                    "16",
                ]
            )

        elapsed = round(time.time() - t0, 1)
        print(f"[CPU Sync] Upload complete in {elapsed}s.", flush=True)
        return {"uploaded_checked": len(ready_dirs), "elapsed_s": elapsed}
    finally:
        _cleanup_rclone_conf(conf_path)


@app.local_entrypoint()
def main(
    csv_path: str = "data/complexes_viral_150.csv",
    start: int = 0,
    limit: int = 130,
    num_trunk_recycles: int = 3,
    num_diffn_timesteps: int = 200,
    seed: int = 42,
    gpu: str = "A100-80GB",
    workers_per_gpu: int = 2,
    containers: int = 2,
    msa_folder_id: str = DEFAULT_MSA_CHAINS_FOLDER_ID,
    out_folder_id: str = DEFAULT_CHAI1_OUT_FOLDER_ID,
) -> None:
    if csv_path.upper() == "ALL":
        paths = [Path("data/complexes_41.csv"), Path("data/complexes_viral_150.csv")]
    else:
        paths = [Path(p.strip()) for p in csv_path.split(",") if p.strip()]

    all_complexes = _load_complexes_from_csv(paths)
    sliced = all_complexes[start : start + limit] if limit > 0 else all_complexes[start:]
    print(
        f"[Orchestrator] Loaded {len(all_complexes)} total -> slice[{start}:{start + len(sliced)}] "
        f"= {len(sliced)} complexes.",
        flush=True,
    )

    prep = prepare_chai1_cpu.remote(
        complexes=sliced,
        msa_folder_id=msa_folder_id,
        out_folder_id=out_folder_id,
    )
    pending: list[dict[str, Any]] = prep["pending"]
    if not pending:
        print("[Orchestrator] 100% complexes in slice already complete on Drive!")
        return

    # LPT scheduling: longest sequences first to eliminate straggler tail
    pending.sort(key=lambda x: x["total_aa"], reverse=True)

    avg_aa = sum(c["total_aa"] for c in pending) / len(pending)
    est_rate = 2.69 if gpu == "A100-80GB" else 2.19
    est_min_per_ca = 4.0 if avg_aa >= 650 else 2.5
    est_gpu_hrs = (len(pending) * est_min_per_ca) / 60.0
    est_usd = est_gpu_hrs * est_rate

    print(
        f"[Orchestrator] Running {len(pending)} pending complexes | Mean={avg_aa:.1f} aa | "
        f"recycles={num_trunk_recycles}, diffn_steps={num_diffn_timesteps}, seed={seed} | "
        f"GPU={gpu} x {containers} ({workers_per_gpu} workers/GPU)\n"
        f"[Orchestrator] Estimated GPU time: ~{est_gpu_hrs:.2f} GPU-hr (~${est_usd:.2f}).",
        flush=True,
    )

    num_c = max(1, min(containers, len(pending)))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(num_c)]
    for idx, item in enumerate(pending):
        shards[idx % num_c].append(item)

    gpu_fn = run_chai1_gpu_a100_80 if gpu == "A100-80GB" else run_chai1_gpu_a100_40
    handles = [
        gpu_fn.spawn(
            shard, workers_per_gpu, num_trunk_recycles, num_diffn_timesteps, seed
        )
        for shard in shards
        if shard
    ]
    summaries = [h.get() for h in handles]

    total_ok = sum(s["ok"] for s in summaries)
    total_fail = sum(s["failed"] for s in summaries)
    total_gpu_s = sum(s["wall_s"] for s in summaries)
    actual_est_usd = (total_gpu_s / 3600.0) * est_rate

    print(
        f"[Orchestrator] GPU Stage finished: OK={total_ok}, Failed={total_fail}, "
        f"Total Billed GPU-sec={total_gpu_s:.0f}s (~${actual_est_usd:.2f}).",
        flush=True,
    )

    sync_res = sync_outputs_cpu.remote(out_folder_id=out_folder_id)
    print(f"[Orchestrator] Drive sync done: {sync_res}", flush=True)
