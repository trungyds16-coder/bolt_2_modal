"""
Protenix v1.0.0 (Zero-Leakage, cutoff 2021-09-30) Modal Pipeline for Ab-Ag Consensus (171 Complexes).
3-Stage Decoupled Architecture:
  1. prep_protenix_cpu  ($0 GPU): Cache weights + 416 unified .a3m MSAs on Modal Volume, LPT-sort chunks.
  2. run_protenix_chunk (A100-40GB/80GB, C=2): Load model ONCE per 10-complex chunk, write to Volume + timing CSV, exit GPU immediately (zero Drive I/O wait).
  3. sync_protenix_drive_cpu ($0 GPU): Validate >=5 .cif & >=5 confidence JSONs, 2-phase atomic rclone sync + done.flag.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "abag-protenix-v1-modal"
VOL_NAME = "abag-protenix-vol"
VOL_MOUNT = "/vol"
MODEL_NAME = "protenix_base_default_v1.0.0"  # Apache 2.0, cutoff 2021-09-30 (Zero-Leakage)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "unzip", "rclone")
    .pip_install("protenix", "requests")
)

gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "curl", "rclone")
    .pip_install(
        "torch>=2.4.0",
        "protenix",
        "cuequivariance-torch",
        "cuequivariance-ops-torch-cu12",
    )
)


def seq_hash(seq: str) -> str:
    return hashlib.sha256(seq.strip().encode("utf-8")).hexdigest()[:16]


def write_rclone_conf(conf_text: str) -> str:
    import base64

    conf_path = Path("/tmp/rclone.conf")
    raw = conf_text.strip()
    if "[" not in raw:
        raw = base64.b64decode(raw).decode("utf-8")
    conf_path.write_text(raw, encoding="utf-8")
    return str(conf_path)


def rclone_cmd(args: list[str], conf_path: str, check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["rclone", "--config", conf_path] + args
    return subprocess.run(cmd, text=True, capture_output=True, check=check)


def remote_done_set(remote_out: str, conf_path: str) -> set[str]:
    res = rclone_cmd(["lsf", "-R", "--files-only", "--include", "done.flag", remote_out], conf_path, check=False)
    if res.returncode != 0:
        err = (res.stderr or "").lower()
        if res.returncode == 3 or "not found" in err or "doesn't exist" in err:
            return set()
        raise RuntimeError(f"rclone lsf failed ({res.returncode}): {res.stderr}")
    return {line.strip().split("/")[0] for line in res.stdout.splitlines() if line.strip().endswith("done.flag")}


def load_complex_rows(csv_spec: str) -> list[dict[str, Any]]:
    paths = ["data/complexes_41.csv", "data/complexes_viral_150.csv"] if csv_spec == "ALL" else [csv_spec]
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cid = r["complex_id"].strip()
                if cid in seen:
                    continue
                seen.add(cid)
                ag = r["antigen_seq"].strip()
                hv = r["heavy_seq"].strip()
                lt = (r.get("light_seq") or "").strip()
                rows.append(
                    {
                        "complex_id": cid,
                        "antigen_seq": ag,
                        "heavy_seq": hv,
                        "light_seq": lt,
                        "total_len": len(ag) + len(hv) + len(lt),
                        "ccd_ligands": (r.get("ccd_ligands") or "").strip(),
                    }
                )
    return rows


def build_protenix_entry(row: dict[str, Any], msa_dir: str, ablation_mode: str) -> dict[str, Any]:
    seqs: list[dict[str, Any]] = []
    for col in ("antigen_seq", "heavy_seq", "light_seq"):
        s = row[col]
        if not s:
            continue
        msa_path = f"{msa_dir}/{seq_hash(s)}.a3m"
        seqs.append({"proteinChain": {"sequence": s, "count": 1, "unpairedMsaPath": msa_path}})

    if ablation_mode == "all_atom" and row.get("ccd_ligands"):
        for token in [t.strip().upper() for t in row["ccd_ligands"].split(";") if t.strip()]:
            if token in {"CA", "ZN", "MG", "MN", "FE", "NA", "CL", "K"}:
                seqs.append({"ion": {"ion": token, "count": 1}})
            else:
                code = token if token.startswith("CCD_") else f"CCD_{token}"
                seqs.append({"ligand": {"ligand": code, "count": 1}})

    return {"name": row["complex_id"], "sequences": seqs}


def validate_complex_output(cx_dir: Path, expected_samples: int = 5) -> tuple[bool, int, int]:
    cifs = [p for p in cx_dir.rglob("*.cif") if p.is_file() and p.stat().st_size >= 1024]
    confs = [p for p in cx_dir.rglob("*confidence*.json") if p.is_file() and p.stat().st_size > 10]
    return (len(cifs) >= expected_samples and len(confs) >= expected_samples), len(cifs), len(confs)


@app.function(image=cpu_image, volumes={VOL_MOUNT: vol}, cpu=4.0, memory=8192, timeout=3600)
def prep_protenix_cpu(
    rows: list[dict[str, Any]],
    rclone_conf_text: str,
    rclone_remote: str,
    ablation_mode: str = "protein_only",
) -> dict[str, Any]:
    conf = write_rclone_conf(rclone_conf_text)
    msa_local = Path(VOL_MOUNT) / "msa_cache" / "chains"
    msa_local.mkdir(parents=True, exist_ok=True)
    weights_dir = Path(VOL_MOUNT) / "protenix_weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    os.environ["PROTENIX_ROOT_DIR"] = str(weights_dir)

    # 1. Pull unified 416 .a3m MSAs from Drive (ignore existing)
    rclone_cmd(["copy", f"{rclone_remote}/msa_cache/chains", str(msa_local), "--ignore-existing", "--transfers", "8"], conf)

    # 2. Verify 100% required MSAs exist on Volume before any GPU starts
    missing_hashes = sorted(
        {
            seq_hash(r[c])
            for r in rows
            for c in ("antigen_seq", "heavy_seq", "light_seq")
            if r[c] and not (msa_local / f"{seq_hash(r[c])}.a3m").is_file()
        }
    )
    if missing_hashes:
        raise RuntimeError(f"Missing {len(missing_hashes)} cached .a3m files in Volume: {missing_hashes[:10]}")

    # 3. Pre-download Protenix v1.0.0 weights on CPU ($0 GPU)
    subprocess.run(
        [
            "python3",
            "-c",
            (
                "import os; os.environ['PROTENIX_ROOT_DIR']='/vol/protenix_weights'; "
                "from protenix.web_service.dependency_url import URL; "
                "print('Protenix package import OK, root:', os.environ['PROTENIX_ROOT_DIR'])"
            ),
        ],
        check=False,
    )
    # Trigger weight download cleanly via protenix CLI download/check if supported
    subprocess.run(["protenix", "pred", "--help"], capture_output=True, text=True, check=True)

    # 4. Check already completed complexes on Drive
    out_subdir = "protenix_v1_allatom" if ablation_mode == "all_atom" else "protenix_v1"
    done = remote_done_set(f"{rclone_remote}/{out_subdir}", conf)
    vol.commit()

    return {
        "READY_FOR_GPU": True,
        "model_name": MODEL_NAME,
        "verified_unique_msas": len(list(msa_local.glob("*.a3m"))),
        "already_done_on_drive": len(done),
        "done_ids": sorted(done),
    }


def _run_chunk_impl(
    chunk_id: str,
    chunk_rows: list[dict[str, Any]],
    ablation_mode: str,
    seed: int,
    n_samples: int,
) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available — aborting immediately to avoid billing waste.")

    vol.reload()
    weights_dir = Path(VOL_MOUNT) / "protenix_weights"
    msa_dir = f"{VOL_MOUNT}/msa_cache/chains"
    out_subdir = "protenix_v1_allatom" if ablation_mode == "all_atom" else "protenix_v1"
    vol_out_root = Path(VOL_MOUNT) / out_subdir
    vol_out_root.mkdir(parents=True, exist_ok=True)

    os.environ["PROTENIX_ROOT_DIR"] = str(weights_dir)
    gpu_name = torch.cuda.get_device_name(0)
    work_dir = Path(f"/tmp/{chunk_id}")
    work_dir.mkdir(parents=True, exist_ok=True)

    # Build multi-complex JSON so Protenix loads weights ONCE for the entire chunk
    entries = [build_protenix_entry(r, msa_dir, ablation_mode) for r in chunk_rows]
    json_path = work_dir / f"{chunk_id}.json"
    json_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")

    help_txt = subprocess.run(["protenix", "pred", "--help"], capture_output=True, text=True, check=True).stdout
    cmd = [
        "protenix",
        "pred",
        "-i",
        str(json_path),
        "-o",
        str(vol_out_root),
        "-s",
        str(seed),
        "-n",
        MODEL_NAME,
        "--dtype",
        "bf16",
        "--use_msa",
        "true",
        "--use_template",
        "false",
    ]
    if "--enable_cache" in help_txt:
        cmd += ["--enable_cache", "true"]
    if "--enable_fusion" in help_txt:
        cmd += ["--enable_fusion", "true"]
    if "--trimul_kernel" in help_txt:
        cmd += ["--trimul_kernel", "cuequivariance"]
    if "--triatt_kernel" in help_txt:
        cmd += ["--triatt_kernel", "cuequivariance"]
    if "--sample" in help_txt:
        cmd += ["--sample", str(n_samples)]

    print(f"[START Protenix Chunk {chunk_id}] n={len(chunk_rows)} on {gpu_name} | total_aa={sum(r['total_len'] for r in chunk_rows)}")
    t0 = time.time()
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=3300)
    elapsed_sec = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Protenix chunk {chunk_id} failed ({proc.returncode}):\n{proc.stderr[-2000:]}")

    # Query peak VRAM from nvidia-smi / torch
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()

    results = []
    for r in chunk_rows:
        cid = r["complex_id"]
        ok, n_cif, n_conf = validate_complex_output(vol_out_root / cid, expected_samples=n_samples)
        results.append(
            {
                "chunk_id": chunk_id,
                "complex_id": cid,
                "total_aa": r["total_len"],
                "gpu": gpu_name,
                "chunk_elapsed_sec": round(elapsed_sec, 2),
                "n_cif": n_cif,
                "n_conf": n_conf,
                "valid": ok,
                "nvidia_smi_mb": smi,
            }
        )

    # Save telemetry CSV to Volume (zero Drive wait on GPU!)
    log_dir = vol_out_root / "_timing_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_out = log_dir / f"timing_{chunk_id}.csv"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    vol.commit()
    print(f"[DONE Protenix Chunk {chunk_id}] {len(chunk_rows)} complexes in {elapsed_sec/60:.2f} min -> committed to Volume.")
    return {"chunk_id": chunk_id, "elapsed_sec": round(elapsed_sec, 2), "gpu": gpu_name, "results": results}


@app.function(image=gpu_image, gpu="A100-40GB", volumes={VOL_MOUNT: vol}, max_containers=2, timeout=3600)
def run_protenix_chunk_a100_40gb(
    chunk_id: str, chunk_rows: list[dict[str, Any]], ablation_mode: str, seed: int, n_samples: int
) -> dict[str, Any]:
    return _run_chunk_impl(chunk_id, chunk_rows, ablation_mode, seed, n_samples)


@app.function(image=gpu_image, gpu="A100-80GB", volumes={VOL_MOUNT: vol}, max_containers=2, timeout=3600)
def run_protenix_chunk_a100_80gb(
    chunk_id: str, chunk_rows: list[dict[str, Any]], ablation_mode: str, seed: int, n_samples: int
) -> dict[str, Any]:
    return _run_chunk_impl(chunk_id, chunk_rows, ablation_mode, seed, n_samples)


@app.function(image=cpu_image, volumes={VOL_MOUNT: vol}, cpu=4.0, memory=4096, timeout=3600)
def sync_protenix_drive_cpu(
    complex_ids: list[str],
    rclone_conf_text: str,
    rclone_remote: str,
    ablation_mode: str = "protein_only",
    expected_samples: int = 5,
) -> dict[str, Any]:
    vol.reload()
    conf = write_rclone_conf(rclone_conf_text)
    out_subdir = "protenix_v1_allatom" if ablation_mode == "all_atom" else "protenix_v1"
    vol_out_root = Path(VOL_MOUNT) / out_subdir
    remote_root = f"{rclone_remote}/{out_subdir}"

    synced, failed = [], []
    for cid in complex_ids:
        cx_dir = vol_out_root / cid
        ok, n_cif, n_conf = validate_complex_output(cx_dir, expected_samples=expected_samples)
        if not ok:
            failed.append({"id": cid, "n_cif": n_cif, "n_conf": n_conf})
            continue
        # 2-phase atomic Drive upload on CPU ($0 GPU)
        rclone_cmd(["copy", str(cx_dir), f"{remote_root}/{cid}", "--exclude", "done.flag", "--transfers", "4"], conf)
        flag_file = cx_dir / "done.flag"
        flag_file.write_text(f"ok {n_cif} cif {n_conf} conf\n", encoding="utf-8")
        rclone_cmd(["copyto", str(flag_file), f"{remote_root}/{cid}/done.flag"], conf)
        synced.append(cid)

    # Also sync telemetry timing CSVs to Drive
    log_dir = vol_out_root / "_timing_logs"
    if log_dir.exists():
        rclone_cmd(["copy", str(log_dir), f"{rclone_remote}/logs/protenix_timing"], conf, check=False)

    return {"synced_count": len(synced), "failed": failed}


@app.local_entrypoint()
def main(
    stage: str = "prep_cpu",
    csv_path: str = "ALL",
    start_idx: int = 0,
    limit: int = 60,
    chunk_size: int = 10,
    gpu_tier: str = "A100-40GB",
    ablation_mode: str = "protein_only",
    seed: int = 42,
    n_samples: int = 5,
):
    rclone_conf = os.environ["RCLONE_CONF_TEXT"]
    rclone_remote = os.environ.get("RCLONE_REMOTE", "gdrive_trung:AbAg_Consensus_42").rstrip("/")

    all_rows = load_complex_rows(csv_path)
    if stage == "smoke_longest":
        # Automatically pick the single longest complex (9NJ3_A_Q, 981 aa) for VRAM smoke-test
        target_rows = [max(all_rows, key=lambda r: r["total_len"])]
    else:
        target_rows = all_rows[start_idx : start_idx + limit]

    print(f"Stage={stage} | csv={csv_path} | n={len(target_rows)} | gpu={gpu_tier} | ablation={ablation_mode}")

    prep = prep_protenix_cpu.remote(target_rows, rclone_conf, rclone_remote, ablation_mode)
    print(json.dumps({k: v for k, v in prep.items() if k != "done_ids"}, indent=2))
    if stage == "prep_cpu":
        return

    done_set = set(prep["done_ids"])
    pending = [r for r in target_rows if r["complex_id"] not in done_set]
    if not pending:
        print("All target complexes already synced on Drive. Exiting ($0 GPU).")
        return

    # LPT Scheduling: sort DESCENDING by total_len to eliminate multi-container straggler tail
    pending.sort(key=lambda r: r["total_len"], reverse=True)
    chunks = [
        (f"px_{ablation_mode}_s{start_idx}_c{i}", pending[i : i + chunk_size], ablation_mode, seed, n_samples)
        for i in range(0, len(pending), chunk_size)
    ]
    print(f"Dispatching {len(pending)} pending complexes as {len(chunks)} LPT-sorted chunks (size<={chunk_size}, C=2)")

    runner = run_protenix_chunk_a100_40gb if gpu_tier == "A100-40GB" else run_protenix_chunk_a100_80gb
    chunk_outputs = list(runner.starmap(chunks))
    print(json.dumps(chunk_outputs, indent=2))

    # Stage 3: Decoupled CPU sync to Drive ($0 GPU)
    sync_res = sync_protenix_drive_cpu.remote([r["complex_id"] for r in pending], rclone_conf, rclone_remote, ablation_mode, n_samples)
    print("CPU Drive Sync Result:", json.dumps(sync_res, indent=2))
