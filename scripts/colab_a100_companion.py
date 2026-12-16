"""
Colab Pro (200 Compute Units) Companion Runner (v2.1 — Hardened).
Shares the exact complexes CSV & Google Drive done.flag checkpoint layout with modal_pipeline.py,
so ColabFold (AF2-Multimer v3) jobs resume seamlessly across Modal and Colab A100.

Safety fixes over v2 zip:
  1. Fail-fast GPU backend check (aborts immediately if JAX fell back to CPU).
  2. Proper --amber / --no-amber toggle (BooleanOptionalAction).
  3. Atomic checkpointing: writes outputs locally first, validates >= 1024B .pdb/.cif,
     copies artifacts to Drive, and ONLY THEN writes JSON done.flag.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess


def assert_gpu_backend() -> None:
    import jax

    backend = jax.default_backend()
    if backend != "gpu":
        raise RuntimeError(f"JAX backend is '{backend}', expected 'gpu'. Check Colab runtime / jax[cuda12].")


def validate_struct_outputs(local_dir: Path, min_bytes: int = 1024) -> list[Path]:
    valid = [
        p
        for ext in ("*.cif", "*.pdb")
        for p in local_dir.rglob(ext)
        if p.is_file() and p.stat().st_size >= min_bytes
    ]
    if not valid:
        raise RuntimeError(f"No valid .cif/.pdb (>= {min_bytes} bytes) produced in {local_dir}")
    return valid


def copy_results_atomic(local_dir: Path, drive_cdir: Path, complex_id: str, valid_files: list[Path]) -> None:
    drive_cdir.mkdir(parents=True, exist_ok=True)
    for item in local_dir.iterdir():
        if item.name == "done.flag":
            continue
        dst = drive_cdir / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst)

    flag_payload = {
        "complex_id": complex_id,
        "model": "colabfold",
        "runner": "colab_a100_companion",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_struct_files": len(valid_files),
        "total_bytes": sum(p.stat().st_size for p in valid_files),
    }
    (drive_cdir / "done.flag").write_text(json.dumps(flag_payload, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--drive_out", required=True)
    ap.add_argument("--start_idx", type=int, default=0)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--num_recycle", type=int, default=3)
    ap.add_argument("--amber", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--skip_gpu_check", action="store_true", help="For local dry-run testing only")
    args = ap.parse_args()

    if not args.skip_gpu_check:
        assert_gpu_backend()

    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[args.start_idx : args.start_idx + args.limit]

    out_root = Path(args.drive_out)
    out_root.mkdir(parents=True, exist_ok=True)

    for idx, r in enumerate(rows, start=args.start_idx):
        cid = r["complex_id"].strip()
        drive_cdir = out_root / cid
        if (drive_cdir / "done.flag").exists():
            print(f"[{idx}] SKIP {cid} (already done)")
            continue

        local_dir = Path(f"/tmp/colabfold/{cid}")
        if local_dir.exists():
            shutil.rmtree(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)

        seqs = [r["antigen_seq"].strip(), r["heavy_seq"].strip()]
        light = (r.get("light_seq") or "").strip()
        if light:
            seqs.append(light)
        fasta = local_dir / f"{cid}.fasta"
        fasta.write_text(f">{cid}\n{':'.join(seqs)}\n", encoding="utf-8")

        cmd = [
            "colabfold_batch",
            str(fasta),
            str(local_dir),
            "--model-type",
            "alphafold2_multimer_v3",
            "--num-recycle",
            str(args.num_recycle),
        ]
        if args.amber:
            cmd.extend(["--amber", "--use-gpu-relax"])

        print(f"[{idx}] Running ColabFold A100 for {cid}...")
        try:
            subprocess.run(cmd, check=True)
            valid = validate_struct_outputs(local_dir)
            copy_results_atomic(local_dir, drive_cdir, cid, valid)
            print(f"[{idx}] DONE {cid} ({len(valid)} files)")
        except Exception as exc:
            print(f"[{idx}] FAIL {cid}: {exc}")


if __name__ == "__main__":
    main()
