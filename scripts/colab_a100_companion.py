"""
Colab Pro Companion Hub (v2.5 — Unified Single-MSA SSoT + Zero-Wait A100 Gate).

Role in the 4-Platform 1-to-1 Compute Split:
  1. `--mode prep_cpu` (Free Colab CPU, 0 CU):
       - Verifies 100% of pending complexes have pre-computed `.a3m` in Drive `msa_cache/chains/{sha}.a3m`
         (or legacy `msa_cache/colabfold/` — zero Drive multimer duplication required!)
       - Optionally pre-downloads AF2-Multimer v3 params into Drive `weights/colabfold/` (`--download_weights`)
  2. `--mode fold` (Colab Pro A100, 200 CU/mo — Pure GPU Only):
       - Runs `--strict_cached_msa` pre-flight gate BEFORE folding (refuses to burn A100 waiting on MMseqs2)
       - Assembles multimer `.a3m` on the fly in `/tmp` from unified `msa_cache/chains/{sha}.a3m`
       - Uses `--num-relax 1`, JAX unified memory flags, and cached params if present
       - Fail-fast checks BOTH `jax.default_backend() == "gpu"` AND `openmm` CUDA platform
  3. `--mode audit` (Free Colab CPU):
       - Cross-checks all 4 model folders (`boltz2`, `openfold3`, `chai1`, `colabfold`)
  4. `--mode analyze` (Free Colab CPU):
       - Runs `analyze_consensus.py` + DockQ v2 + Q1 statistics directly on Drive outputs
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ALL_MODELS = ("boltz2", "openfold3", "chai1", "colabfold")


def configure_jax_memory_env() -> None:
    os.environ.setdefault("TF_FORCE_UNIFIED_MEMORY", "1")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")


def assert_gpu_backend(require_openmm_cuda: bool = True) -> None:
    configure_jax_memory_env()
    import jax

    backend = jax.default_backend()
    if backend != "gpu":
        raise RuntimeError(f"JAX backend is '{backend}', expected 'gpu'. Check Colab runtime / jax[cuda12].")

    if require_openmm_cuda:
        import openmm

        try:
            openmm.Platform.getPlatformByName("CUDA")
        except Exception as exc:
            raise RuntimeError(f"OpenMM CUDA platform unavailable for --amber --use-gpu-relax: {exc}") from exc


def validate_struct_outputs(
    local_dir: Path,
    min_bytes: int = 1024,
    require_relaxed: bool = False,
    require_scores: bool = False,
) -> list[Path]:
    if require_relaxed:
        valid = [
            p
            for p in local_dir.rglob("*_relaxed_rank_001_*.pdb")
            if p.is_file() and p.stat().st_size >= min_bytes
        ]
        if not valid:
            raise RuntimeError(f"No *_relaxed_rank_001_*.pdb (>= {min_bytes} bytes) produced in {local_dir}")
    else:
        valid = [
            p
            for ext in ("*.cif", "*.pdb")
            for p in local_dir.rglob(ext)
            if p.is_file() and p.stat().st_size >= min_bytes
        ]
        if not valid:
            raise RuntimeError(f"No valid .cif/.pdb (>= {min_bytes} bytes) produced in {local_dir}")

    if require_scores:
        scores = [
            p
            for p in local_dir.rglob("*_scores_rank_001_*.json")
            if p.is_file() and p.stat().st_size > 10
        ]
        if not scores:
            raise RuntimeError(f"Missing *_scores_rank_001_*.json in {local_dir}")
    return valid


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


def assemble_colabfold_multimer_a3m(chain_seqs: list[str], chain_a3ms: list[str]) -> str:
    """Assembles a ColabFold multimer `.a3m` on the fly from per-chain `.a3m` files in unified cache."""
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


def has_all_chain_msas(chains_dir: Path | None, row: dict) -> list[Path] | None:
    """Returns ordered per-chain `.a3m` paths from unified `msa_cache/chains/` if 100% present."""
    if not chains_dir or not chains_dir.exists():
        return None
    paths: list[Path] = []
    for col in ("antigen_seq", "heavy_seq", "light_seq"):
        s = (row.get(col) or "").strip()
        if not s:
            continue
        p = chains_dir / f"{seq_hash(s)}.a3m"
        if not p.exists() or p.stat().st_size <= 10:
            return None
        paths.append(p)
    return paths if paths else None


def resolve_cached_msa(msa_dir: Path | None, complex_id: str) -> Path | None:
    if not msa_dir or not msa_dir.exists():
        return None
    for cand in (msa_dir / complex_id / f"{complex_id}.a3m", msa_dir / f"{complex_id}.a3m"):
        if cand.exists() and cand.stat().st_size > 10:
            return cand
    sub = msa_dir / complex_id
    if sub.exists():
        hits = sorted(sub.glob("*.a3m"))
        if hits and hits[0].stat().st_size > 10:
            return hits[0]
    return None


def verify_cached_msas_for_slice(
    rows: list[dict],
    drive_out: Path,
    msa_dir: Path,
    strict: bool = True,
    chains_dir: Path | None = None,
) -> dict:
    pending = []
    missing = []
    for r in rows:
        cid = r["complex_id"].strip()
        if (drive_out / cid / "done.flag").exists():
            continue
        pending.append(cid)
        has_unified = has_all_chain_msas(chains_dir, r) is not None
        has_legacy = resolve_cached_msa(msa_dir, cid) is not None
        if not has_unified and not has_legacy:
            missing.append(cid)

    if strict and missing:
        raise RuntimeError(
            f"Missing pre-computed .a3m for {len(missing)}/{len(pending)} pending complexes "
            f"(first 5: {missing[:5]}) in unified {chains_dir} or {msa_dir}. "
            "Run Modal `stage=prep_cpu` / `stage=msa_cpu` BEFORE starting A100!"
        )
    return {
        "total_in_slice": len(rows),
        "pending_complexes": len(pending),
        "cached_msas_ready": len(pending) - len(missing),
        "missing_ids": missing,
    }


def copy_results_atomic(local_dir: Path, drive_cdir: Path, complex_id: str, valid_files: list[Path]) -> None:
    drive_cdir.mkdir(parents=True, exist_ok=True)
    copied_checks: list[tuple[Path, int]] = []
    for item in local_dir.iterdir():
        if item.name == "done.flag":
            continue
        dst = drive_cdir / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst)
            copied_checks.append((dst, item.stat().st_size))

    if hasattr(os, "sync"):
        try:
            os.sync()
        except OSError:
            pass

    for dst_file, expected_size in copied_checks:
        if not dst_file.exists() or dst_file.stat().st_size != expected_size:
            raise RuntimeError(f"Drive FUSE verification mismatch for {dst_file}")

    flag_payload = {
        "complex_id": complex_id,
        "model": "colabfold",
        "runner": "colab_a100_companion_v2.4",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_struct_files": len(valid_files),
        "total_bytes": sum(p.stat().st_size for p in valid_files),
    }
    (drive_cdir / "done.flag").write_text(json.dumps(flag_payload, indent=2), encoding="utf-8")


def _has_valid_model_artifacts(cdir: Path, model_name: str) -> tuple[bool, str]:
    if not cdir.exists():
        return False, "missing_dir"
    has_flag = (cdir / "done.flag").exists()
    structs = [
        p
        for ext in ("*.cif", "*.pdb")
        for p in cdir.rglob(ext)
        if p.is_file() and p.stat().st_size >= 1024
    ]
    if model_name == "boltz2":
        confs = list(cdir.rglob("confidence_*_model_*.json"))
    elif model_name == "openfold3":
        confs = list(cdir.rglob("*_confidences_aggregated.json"))
    elif model_name == "chai1":
        confs = list(cdir.rglob("scores.model_idx_*.npz"))
    else:
        confs = list(cdir.rglob("*_scores_rank_001_*.json"))

    if has_flag and structs and confs:
        return True, "complete"
    if has_flag and (not structs or not confs):
        return False, "broken_done_flag"
    if structs and not has_flag:
        return False, "incomplete_no_flag"
    return False, "pending"


def audit_drive_checkpoints(csv_path: Path, drive_root: Path) -> dict:
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cids = [r["complex_id"].strip() for r in rows]

    report: dict[str, dict] = {"total_complexes": len(cids), "models": {}}
    for m in ALL_MODELS:
        complete = 0
        broken: list[str] = []
        incomplete: list[str] = []
        missing_indices: list[int] = []
        for idx, cid in enumerate(cids):
            ok, reason = _has_valid_model_artifacts(drive_root / m / cid, m)
            if ok:
                complete += 1
            else:
                missing_indices.append(idx)
                if reason == "broken_done_flag":
                    broken.append(cid)
                elif reason == "incomplete_no_flag":
                    incomplete.append(cid)
        report["models"][m] = {
            "complete": complete,
            "remaining": len(cids) - complete,
            "broken_done_flags": broken,
            "incomplete_no_flag": incomplete,
            "next_start_idx": missing_indices[0] if missing_indices else None,
        }
    return report


def run_prep_cpu_mode(args) -> None:
    drive_out = Path(args.drive_out) if args.drive_out else (Path(args.drive_root) / "colabfold")
    msa_dir = Path(args.msa_dir) if args.msa_dir else (Path(args.drive_root) / "msa_cache" / "colabfold")
    chains_dir = Path(args.chains_dir) if args.chains_dir else (Path(args.drive_root) / "msa_cache" / "chains")
    weights_dir = Path(args.weights_dir) if args.weights_dir else (Path(args.drive_root) / "weights" / "colabfold")

    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[args.start_idx : args.start_idx + args.limit]

    msa_status = verify_cached_msas_for_slice(
        rows, drive_out, msa_dir, strict=args.strict_cached_msa, chains_dir=chains_dir
    )

    weights_downloaded = False
    if args.download_weights:
        from colabfold.download import download_alphafold_params

        weights_dir.mkdir(parents=True, exist_ok=True)
        download_alphafold_params("alphafold2_multimer_v3", weights_dir)
        weights_downloaded = True

    print(
        json.dumps(
            {
                "READY_FOR_A100": len(msa_status["missing_ids"]) == 0,
                **msa_status,
                "chains_dir": str(chains_dir),
                "weights_dir": str(weights_dir),
                "weights_cached": weights_dir.exists() and any(weights_dir.iterdir()),
                "weights_downloaded_now": weights_downloaded,
            },
            indent=2,
        )
    )


def run_fold_mode(args) -> None:
    drive_out = Path(args.drive_out) if args.drive_out else (Path(args.drive_root) / "colabfold")
    msa_dir = Path(args.msa_dir) if args.msa_dir else (Path(args.drive_root) / "msa_cache" / "colabfold")
    chains_dir = Path(args.chains_dir) if args.chains_dir else (Path(args.drive_root) / "msa_cache" / "chains")
    weights_dir = Path(args.weights_dir) if args.weights_dir else (Path(args.drive_root) / "weights" / "colabfold")

    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[args.start_idx : args.start_idx + args.limit]

    # Strict pre-flight gate BEFORE GPU check/work: zero A100 idle wait on MMseqs2!
    if args.strict_cached_msa:
        preflight = verify_cached_msas_for_slice(
            rows, drive_out, msa_dir, strict=True, chains_dir=chains_dir
        )
        print(f"[Colab A100 Gate OK] {preflight}")

    if not args.skip_gpu_check:
        assert_gpu_backend(require_openmm_cuda=args.amber)
    else:
        configure_jax_memory_env()

    drive_out.mkdir(parents=True, exist_ok=True)
    has_weights_cache = weights_dir.exists() and any(weights_dir.iterdir())
    t_start = time.time()
    max_sec = args.max_runtime_minutes * 60 if args.max_runtime_minutes > 0 else 0
    consecutive_failures = 0

    for idx, r in enumerate(rows, start=args.start_idx):
        if max_sec and (time.time() - t_start) > max_sec:
            print(f"[Soft Stop] Reached --max_runtime_minutes={args.max_runtime_minutes}; stopping cleanly (<3h).")
            break

        cid = r["complex_id"].strip()
        drive_cdir = drive_out / cid
        if (drive_cdir / "done.flag").exists():
            print(f"[{idx}] SKIP {cid} (already done)")
            continue

        local_dir = Path(f"/tmp/colabfold/{cid}")
        shutil.rmtree(local_dir, ignore_errors=True)
        local_dir.mkdir(parents=True, exist_ok=True)

        chain_paths = has_all_chain_msas(chains_dir, r)
        if chain_paths is not None:
            cseqs = [r["antigen_seq"].strip(), r["heavy_seq"].strip()]
            light = (r.get("light_seq") or "").strip()
            if light:
                cseqs.append(light)
            chain_texts = [p.read_text(encoding="utf-8") for p in chain_paths]
            input_path = local_dir / f"{cid}.a3m"
            input_path.write_text(assemble_colabfold_multimer_a3m(cseqs, chain_texts), encoding="utf-8")
            print(f"[{idx}] Assembled multimer MSA in /tmp from unified chains/ for {cid}")
        else:
            cached_a3m = resolve_cached_msa(msa_dir, cid)
            if cached_a3m is not None:
                input_path = local_dir / f"{cid}.a3m"
                shutil.copy2(cached_a3m, input_path)
                print(f"[{idx}] Using cached legacy Drive MSA for {cid}: {cached_a3m}")
            else:
                seqs = [r["antigen_seq"].strip(), r["heavy_seq"].strip()]
                light = (r.get("light_seq") or "").strip()
                if light:
                    seqs.append(light)
                input_path = local_dir / f"{cid}.fasta"
                input_path.write_text(f">{cid}\n{':'.join(seqs)}\n", encoding="utf-8")
                print(f"[{idx}] No cached MSA found; querying MMseqs2 server for {cid}...")

        cmd = [
            "colabfold_batch",
            str(input_path),
            str(local_dir),
            "--model-type",
            "alphafold2_multimer_v3",
            "--num-recycle",
            str(args.num_recycle),
        ]
        if has_weights_cache:
            cmd.extend(["--data", str(weights_dir)])
        if args.amber:
            cmd.extend(["--amber", "--use-gpu-relax", "--num-relax", str(args.num_relax)])

        try:
            subprocess.run(cmd, check=True, timeout=args.per_complex_timeout)
            valid = validate_struct_outputs(
                local_dir,
                require_relaxed=args.amber,
                require_scores=True,
            )
            copy_results_atomic(local_dir, drive_cdir, cid, valid)
            consecutive_failures = 0
            print(f"[{idx}] DONE {cid} ({len(valid)} files)")
        except Exception as exc:
            consecutive_failures += 1
            print(f"[{idx}] FAIL {cid} ({consecutive_failures}/{args.max_consecutive_failures}): {exc}")
            if consecutive_failures >= args.max_consecutive_failures:
                raise SystemExit(
                    f"[CIRCUIT BREAKER] Aborting Colab A100 run after {consecutive_failures} consecutive failures."
                ) from exc
        finally:
            shutil.rmtree(local_dir, ignore_errors=True)


def run_analyze_mode(args) -> None:
    root_dir = Path(__file__).resolve().parents[1]
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))
    from scripts import analyze_consensus as ac

    drive_root = Path(args.drive_root)
    out_dir = Path(args.out_dir) if args.out_dir else drive_root
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = Path(args.ground_truth_dir) if args.ground_truth_dir else None

    rows = ac.analyze_directory(
        drive_root,
        csv_path=Path(args.csv),
        ground_truth_dir=gt_dir,
    )
    if not rows:
        print("No completed complexes found for analysis.")
        return

    out_csv = out_dir / "consensus_summary.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    stats = ac.summarize_q1_stats(rows)
    out_json = out_dir / "q1_stats.json"
    out_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} rows -> {out_csv}")
    print(f"Wrote Q1 stats -> {out_json}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prep_cpu", "fold", "audit", "analyze"], default="fold")
    ap.add_argument("--csv", required=True, help="Path to complexes CSV")
    ap.add_argument("--drive_root", default=".", help="Root folder containing boltz2/, openfold3/, chai1/, colabfold/")
    ap.add_argument("--drive_out", default="", help="Override output folder for colabfold (defaults to <drive_root>/colabfold)")
    ap.add_argument("--msa_dir", default="", help="Legacy ColabFold multimer .a3m dir (defaults to <drive_root>/msa_cache/colabfold)")
    ap.add_argument("--chains_dir", default="", help="Unified single-chain .a3m cache dir (defaults to <drive_root>/msa_cache/chains)")
    ap.add_argument("--weights_dir", default="", help="Cached AF2-Multimer v3 params dir (defaults to <drive_root>/weights/colabfold)")
    ap.add_argument("--download_weights", action="store_true", help="Download AF2-Multimer v3 weights in --mode prep_cpu")
    ap.add_argument("--strict_cached_msa", action=argparse.BooleanOptionalAction, default=True, help="Refuse A100 fold if any pending complex lacks cached .a3m")
    ap.add_argument("--ground_truth_dir", default="", help="Native PDB/CIF folder for DockQ v2 in --mode analyze")
    ap.add_argument("--out_dir", default="", help="Output folder for --mode analyze (defaults to --drive_root)")
    ap.add_argument("--start_idx", type=int, default=0)
    ap.add_argument("--limit", type=int, default=35)
    ap.add_argument("--num_recycle", type=int, default=3)
    ap.add_argument("--num_relax", type=int, default=1)
    ap.add_argument("--amber", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--per_complex_timeout", type=int, default=1200, help="Hard timeout (sec) per complex on A100")
    ap.add_argument("--max_consecutive_failures", type=int, default=3, help="Circuit breaker after N consecutive failures")
    ap.add_argument("--max_runtime_minutes", type=int, default=165, help="Soft stop to keep session under 3h")
    ap.add_argument("--skip_gpu_check", action="store_true", help="For local dry-run testing only")
    args = ap.parse_args()

    if args.mode == "audit":
        report = audit_drive_checkpoints(Path(args.csv), Path(args.drive_root))
        print(json.dumps(report, indent=2))
        return
    if args.mode == "analyze":
        run_analyze_mode(args)
        return
    if args.mode == "prep_cpu":
        run_prep_cpu_mode(args)
        return
    run_fold_mode(args)


if __name__ == "__main__":
    main()
