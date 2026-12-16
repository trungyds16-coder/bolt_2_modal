"""
Lightning AI Studio ($25 M1 + $15 M2 @ $2.71/hr) Chai-1 Companion Runner (v2.5).

Strict CPU-Prep vs Pure-GPU Separation with Unified `msa_cache/chains/{sha}.a3m` SSoT:
  1. `--mode prep_cpu` (Run on FREE/cheap CPU Studio, $0 GPU):
       - Downloads & verifies Chai-1 weights (`models_v2/*.pt`, `conformers_v1.apkl`, ESM2)
         into `CHAI_DOWNLOADS_DIR` (`--weights_dir/chai1`)
       - Pulls unified canonical `msa_cache/chains/*.a3m` from Drive -> `--msa_cache_dir/chains`
       - Converts each needed chain `.a3m` locally on CPU into `--msa_cache_dir/chai1/*.aligned.pqt`
         with `.done_{h}` checkpoint markers (never uploads duplicate `.aligned.pqt` to Drive!)
       - Prints `READY_FOR_GPU` verification summary
  2. `--mode fold` (Run on GPU Studio @ $2.71/hr — Pure GPU Only!):
       - Fail-fast CUDA check + strict `verify_local_ready()` BEFORE folding any complex
       - ZERO weight downloads and ZERO network MSA pulls on GPU
       - Runs `chai-lab fold` (FASTA strictly outside empty `out_dir`) + atomic Drive `done.flag`

Usage:
  # Step 1 (CPU Studio):
  python scripts/lightning_gpu_companion.py --mode prep_cpu --csv data/complexes_viral_150.csv

  # Step 2 (GPU Studio):
  python scripts/lightning_gpu_companion.py --mode fold --csv data/complexes_viral_150.csv --start_idx 0 --limit 150
"""

from __future__ import annotations

import argparse
import base64
import configparser
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


def seq_hash(seq: str) -> str:
    return hashlib.sha256(seq.strip().encode("utf-8")).hexdigest()[:16]


def assert_torch_cuda() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable in Lightning AI Studio! Switch Studio to GPU before --mode fold.")


def check_openfold3_version_cutoff(ver_str: str) -> None:
    parts = [int(x) for x in ver_str.split(".")[:2] if x.isdigit()]
    if len(parts) >= 2 and tuple(parts) >= (0, 5):
        raise RuntimeError(
            f"OpenFold3 {ver_str} uses OpenBind-0 (cutoff 2025-06-30) and leaks >=2024-01-01! "
            "Install 'openfold3[cuequivariance]>=0.4.0,<0.5.0'."
        )


def decode_rclone_conf(raw_conf: str) -> tuple[str, str]:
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
        raise ValueError("Invalid rclone config: no [remote] section found.")
    drive_secs = [s for s in sections if cp.get(s, "type", fallback="").strip().lower() == "drive"]
    return txt.rstrip() + "\n", (drive_secs[0] if drive_secs else sections[0])


def resolve_rclone(rclone_conf_arg: str, rclone_remote_arg: str) -> tuple[str, str, bool]:
    """Returns (conf_path, remote_root, should_cleanup). Auto-checks ~/.config/rclone/rclone.conf as fallback."""
    default_conf = Path.home() / ".config" / "rclone" / "rclone.conf"
    chosen_file = None
    if rclone_conf_arg and Path(rclone_conf_arg).exists():
        chosen_file = Path(rclone_conf_arg)
    elif not (os.environ.get("RCLONE_CONF_TEXT") or os.environ.get("RCLONE_CONF")) and default_conf.exists():
        chosen_file = default_conf

    if chosen_file is not None:
        raw_txt = chosen_file.read_text(encoding="utf-8")
        _, detected = decode_rclone_conf(raw_txt)
        raw_rem = (rclone_remote_arg or os.environ.get("RCLONE_REMOTE") or f"{detected}:AbAg_Consensus_42").strip().rstrip("/")
        remote_root = f"{detected}:{raw_rem}" if ":" not in raw_rem else raw_rem
        return str(chosen_file), remote_root, False

    raw = (os.environ.get("RCLONE_CONF_TEXT") or os.environ.get("RCLONE_CONF") or "").strip()
    if not raw:
        raise RuntimeError(
            "Missing Drive credentials! Set RCLONE_CONF_TEXT / RCLONE_CONF, pass --rclone_conf, "
            "or save ~/.config/rclone/rclone.conf (see scripts/setup_lightning_chai1.sh)."
        )
    conf_txt, detected = decode_rclone_conf(raw)
    fd, tmp_conf = tempfile.mkstemp(prefix="rclone_lt_", suffix=".conf")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(conf_txt)
    os.chmod(tmp_conf, 0o600)
    raw_rem = (rclone_remote_arg or os.environ.get("RCLONE_REMOTE") or f"{detected}:AbAg_Consensus_42").strip().rstrip("/")
    remote_root = f"{detected}:{raw_rem}" if ":" not in raw_rem else raw_rem
    return tmp_conf, remote_root, True


def check_chai1_prep_deps() -> None:
    """Fail-fast check ensuring rclone + pyarrow/fastparquet exist BEFORE running Chai-1 CPU prep."""
    if not shutil.which("rclone"):
        raise RuntimeError("Missing 'rclone' binary. Run `bash scripts/setup_lightning_chai1.sh` first!")
    if not (importlib.util.find_spec("pyarrow") or importlib.util.find_spec("fastparquet")):
        raise RuntimeError(
            "Missing 'pyarrow' (required by `chai-lab a3m-to-pqt`). "
            "Run `pip install pyarrow` or `bash scripts/setup_lightning_chai1.sh` first!"
        )


def remote_exists(conf_path: str, remote_root: str, rel_path: str, retries: int = 3) -> bool:
    last_err = ""
    for attempt in range(retries):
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
        last_err = f"exit {res.returncode}: {res.stderr.strip()[:250]}"
        if attempt + 1 < retries:
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"rclone lsf failed for {rel_path}: {last_err}")


def validate_outputs(local_dir: Path, model_name: str, min_bytes: int = 1024) -> list[Path]:
    structs = [
        p
        for ext in ("*.cif", "*.pdb")
        for p in local_dir.rglob(ext)
        if p.is_file() and p.stat().st_size >= min_bytes
    ]
    if not structs:
        raise RuntimeError(f"No valid .cif/.pdb (>= {min_bytes}B) in {local_dir}")
    if model_name == "openfold3":
        if not list(local_dir.rglob("*_confidences_aggregated.json")):
            raise RuntimeError(f"Missing *_confidences_aggregated.json in {local_dir}")
    elif model_name == "chai1":
        if not list(local_dir.rglob("scores.model_idx_*.npz")):
            raise RuntimeError(f"Missing scores.model_idx_*.npz in {local_dir}")
    return structs


def sync_and_flag(conf_path: str, remote_root: str, local_dir: Path, rel_subpath: str, metadata: dict) -> None:
    res1 = subprocess.run(
        ["rclone", "copy", str(local_dir), f"{remote_root}/{rel_subpath}", "--config", conf_path, "--exclude", "done.flag"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if res1.returncode != 0:
        raise RuntimeError(f"rclone copy failed: {res1.stderr.strip()[:300]}")

    fd, flag_path = tempfile.mkstemp(prefix="done_", suffix=".flag")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        res2 = subprocess.run(
            ["rclone", "copyto", flag_path, f"{remote_root}/{rel_subpath}/done.flag", "--config", conf_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if res2.returncode != 0:
            raise RuntimeError(f"rclone copyto done.flag failed: {res2.stderr.strip()[:300]}")
    finally:
        if os.path.exists(flag_path):
            os.remove(flag_path)


def build_openfold3_cmd(
    query_json_path: Path,
    out_dir: Path,
    diffusion_samples: int = 5,
    msa_mode: str = "cpu_cached",
) -> list[str]:
    return [
        "run_openfold", "predict",
        "--query_json", str(query_json_path),
        "--output_dir", str(out_dir),
        "--num_diffusion_samples", str(diffusion_samples),
        "--use_msa_server", "false" if msa_mode == "cpu_cached" else "true",
        "--use_templates", "false",
    ]


def build_chai1_cmd(
    fasta_path: Path,
    out_dir: Path,
    msa_dir: Path | None = None,
    msa_mode: str = "cpu_cached",
) -> list[str]:
    if fasta_path.resolve().parent == out_dir.resolve():
        raise ValueError("Chai-1 fasta_path must be outside out_dir (chai-lab requires empty out_dir).")
    cmd = ["chai-lab", "fold", str(fasta_path), str(out_dir)]
    if msa_mode == "cpu_cached":
        if msa_dir is None:
            raise ValueError("msa_dir is required when msa_mode='cpu_cached'")
        cmd.extend(["--msa-directory", str(msa_dir)])
    else:
        cmd.append("--use-msa-server")
    return cmd


def _build_openfold3_json(row: dict, main_msas: dict[str, list[str]] | None = None) -> str:
    main_msas = main_msas or {}
    specs = [("A", row["antigen_seq"].strip()), ("H", row["heavy_seq"].strip())]
    light = (row.get("light_seq") or "").strip()
    if light:
        specs.append(("L", light))
    chains = []
    for cid, seq in specs:
        e = {"molecule_type": "protein", "chain_ids": [cid], "sequence": seq}
        if cid in main_msas and main_msas[cid]:
            e["main_msa_file_paths"] = main_msas[cid]
        chains.append(e)
    return json.dumps({"queries": {row["complex_id"].strip(): {"chains": chains, "use_msas": True}}}, indent=2)


def _build_chai1_fasta(row: dict) -> str:
    blocks = [
        f">protein|name=antigen\n{row['antigen_seq'].strip()}",
        f">protein|name=heavy\n{row['heavy_seq'].strip()}",
    ]
    light = (row.get("light_seq") or "").strip()
    if light:
        blocks.append(f">protein|name=light\n{light}")
    return "\n".join(blocks) + "\n"


def verify_local_ready(
    model_name: str,
    weights_dir: Path,
    msa_root: Path,
    rows: list[dict],
    msa_mode: str = "cpu_cached",
) -> dict:
    """
    Pre-flight gate executed BEFORE GPU folding starts.
    Refuses to run GPU if weights or cached MSAs are missing on local disk.
    """
    if model_name == "chai1":
        models_v2 = weights_dir / "models_v2"
        pts = list(models_v2.glob("*.pt")) if models_v2.exists() else []
        apkls = list(weights_dir.rglob("*.apkl")) if weights_dir.exists() else []
        if len(pts) < 6 or not apkls:
            raise RuntimeError(
                f"Chai-1 weights incomplete in {weights_dir} (found {len(pts)} .pt, {len(apkls)} .apkl). "
                "Run `--mode prep_cpu` on a CPU Studio ($0 GPU) first!"
            )
        n_pqt = 0
        if msa_mode == "cpu_cached":
            chai_msa = msa_root / "chai1"
            pqts = list(chai_msa.glob("*.aligned.pqt")) if chai_msa.exists() else []
            if not pqts:
                raise RuntimeError(
                    f"Cached Chai-1 .aligned.pqt MSAs missing in {chai_msa}. "
                    "Run `--mode prep_cpu` on CPU Studio first!"
                )
            chains_dir = msa_root / "chains"
            if chains_dir.exists():
                missing_done = []
                seen_h = set()
                for r in rows:
                    for col in ("antigen_seq", "heavy_seq", "light_seq"):
                        s = (r.get(col) or "").strip()
                        if not s:
                            continue
                        h = seq_hash(s)
                        if h in seen_h:
                            continue
                        seen_h.add(h)
                        if not (chai_msa / f".done_{h}").exists():
                            missing_done.append(h)
                if missing_done:
                    raise RuntimeError(
                        f"Missing {len(missing_done)} local Chai-1 .done_<hash> checkpoints "
                        f"(first 5: {missing_done[:5]}). Run `--mode prep_cpu` on CPU Studio first!"
                    )
            n_pqt = len(pqts)
        return {"weights_ok": True, "models_v2_pts": len(pts), "n_pqt_files": n_pqt}

    # openfold3 fallback
    pts = list(weights_dir.rglob("*.pt")) if weights_dir.exists() else []
    if not pts:
        raise RuntimeError(f"OpenFold3 weights missing in {weights_dir}. Run `--mode prep_cpu` first!")
    verified = 0
    if msa_mode == "cpu_cached":
        chains_dir = msa_root / "chains"
        missing = []
        for r in rows:
            for col in ("antigen_seq", "heavy_seq", "light_seq"):
                s = (r.get(col) or "").strip()
                if s and not (chains_dir / f"{seq_hash(s)}.a3m").exists():
                    missing.append(f"{r['complex_id']}:{col}")
                elif s:
                    verified += 1
        if missing:
            raise RuntimeError(f"Missing {len(missing)} OpenFold3 .a3m files (e.g. {missing[:3]}). Run `--mode prep_cpu` first!")
    return {"weights_ok": True, "weights_pts": len(pts), "verified_chain_msas": verified}


def run_prep_cpu_mode(args, conf_path: str, remote_root: str, weights_dir: Path, msa_root: Path, rows: list[dict]) -> None:
    weights_dir.mkdir(parents=True, exist_ok=True)
    if args.model == "chai1":
        check_chai1_prep_deps()
        print(f"[Lightning CPU Prep] Verifying/downloading Chai-1 weights into {weights_dir}...")
        env = {**os.environ, "CHAI_DOWNLOADS_DIR": str(weights_dir)}
        py_cmd = """
import chai_lab.utils.paths as paths
for comp in [
    "models_v2/feature_embedding.pt",
    "models_v2/token_embedder.pt",
    "models_v2/trunk.pt",
    "models_v2/diffusion_module.pt",
    "models_v2/confidence_head.pt",
    "models_v2/bond_loss_input_proj.pt",
]:
    paths.chai1_component(comp)
paths.cached_conformers.get_path()
if hasattr(paths, "esm_traced_model"):
    paths.esm_traced_model.get_path()
else:
    from chai_lab.data.features.generators.esm import _load_esm_model
    _load_esm_model()
print("Chai-1 weights verified.")
"""
        subprocess.run(["python", "-c", py_cmd], env=env, check=True)
        chains_dir = msa_root / "chains"
        chai_msa = msa_root / "chai1"
        chains_dir.mkdir(parents=True, exist_ok=True)
        chai_msa.mkdir(parents=True, exist_ok=True)
        print(f"[Lightning CPU Prep] Pulling unified {remote_root}/msa_cache/chains -> {chains_dir}...")
        subprocess.run(
            ["rclone", "copy", f"{remote_root}/msa_cache/chains", str(chains_dir), "--config", conf_path, "--ignore-existing"],
            check=True,
        )

        unique_hashes = []
        seen_h = set()
        for r in rows:
            for col in ("antigen_seq", "heavy_seq", "light_seq"):
                s = (r.get(col) or "").strip()
                if s:
                    h = seq_hash(s)
                    if h not in seen_h:
                        seen_h.add(h)
                        unique_hashes.append(h)

        converted = 0
        skipped = 0
        for h in unique_hashes:
            marker = chai_msa / f".done_{h}"
            if marker.exists():
                skipped += 1
                continue
            src_a3m = chains_dir / f"{h}.a3m"
            if not src_a3m.exists() or src_a3m.stat().st_size <= 10:
                raise RuntimeError(
                    f"Missing unified chain A3M {src_a3m}. Run Modal `stage=msa_cpu` first!"
                )
            tmp_in = Path(f"/tmp/lt_chai_a3m_{h}")
            tmp_out = Path(f"/tmp/lt_chai_pqt_{h}")
            shutil.rmtree(tmp_in, ignore_errors=True)
            shutil.rmtree(tmp_out, ignore_errors=True)
            tmp_in.mkdir(parents=True, exist_ok=True)
            tmp_out.mkdir(parents=True, exist_ok=True)
            try:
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
                    shutil.copy2(pqt, chai_msa / pqt.name)
                marker.write_text("ok", encoding="utf-8")
                converted += 1
            finally:
                shutil.rmtree(tmp_in, ignore_errors=True)
                shutil.rmtree(tmp_out, ignore_errors=True)
        print(f"[Lightning CPU Prep] Chai-1 local .aligned.pqt ready: converted={converted}, skipped={skipped}")
    else:
        import importlib.metadata as ilm

        check_openfold3_version_cutoff(ilm.version("openfold3"))
        xdg = weights_dir / ".cache"
        xdg.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "OPENFOLD_CACHE": str(weights_dir), "OPENFOLD_CACHE_DIR": str(weights_dir), "XDG_CACHE_HOME": str(xdg)}
        subprocess.run(["setup_openfold", "--non-interactive"], env=env, check=True)
        local_msa = msa_root / "chains"
        local_msa.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["rclone", "copy", f"{remote_root}/msa_cache/chains", str(local_msa), "--config", conf_path, "--ignore-existing"],
            check=True,
        )

    status = verify_local_ready(args.model, weights_dir, msa_root, rows, msa_mode=args.msa_mode)
    pending = sum(1 for r in rows if not remote_exists(conf_path, remote_root, f"{args.model}/{r['complex_id'].strip()}/done.flag"))
    print(json.dumps({"READY_FOR_GPU": True, "model": args.model, "pending_complexes": pending, **status}, indent=2))


def run_fold_mode(args, conf_path: str, remote_root: str, weights_dir: Path, msa_root: Path, rows: list[dict]) -> None:
    if not args.skip_gpu_check:
        assert_torch_cuda()

    if args.model == "openfold3":
        import importlib.metadata as ilm

        check_openfold3_version_cutoff(ilm.version("openfold3"))

    # Pre-flight local disk gate: ZERO network weight/MSA downloads allowed on GPU!
    ready_info = verify_local_ready(args.model, weights_dir, msa_root, rows, msa_mode=args.msa_mode)
    print(f"[Lightning Pure-GPU Gate OK] {ready_info}")

    t_start = time.time()
    max_sec = args.max_runtime_minutes * 60 if args.max_runtime_minutes > 0 else 0
    consecutive_failures = 0

    for idx, r in enumerate(rows, start=args.start_idx):
        if max_sec and (time.time() - t_start) > max_sec:
            print(f"[Soft Stop] Reached --max_runtime_minutes={args.max_runtime_minutes}; stopping cleanly.")
            break

        cid = r["complex_id"].strip()
        if remote_exists(conf_path, remote_root, f"{args.model}/{cid}/done.flag"):
            print(f"[{idx}] SKIP {cid} (done.flag exists)")
            continue

        in_dir = Path(f"/tmp/lt_{args.model}_in/{cid}")
        out_dir = Path(f"/tmp/lt_{args.model}_out/{cid}")
        shutil.rmtree(in_dir, ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            if args.model == "openfold3":
                main_msas = {}
                if args.msa_mode == "cpu_cached":
                    for role, col in (("A", "antigen_seq"), ("H", "heavy_seq"), ("L", "light_seq")):
                        s = (r.get(col) or "").strip()
                        if s:
                            main_msas[role] = [str(msa_root / "chains" / f"{seq_hash(s)}.a3m")]
                qfile = in_dir / f"{cid}.json"
                qfile.write_text(_build_openfold3_json(r, main_msas), encoding="utf-8")
                env = {
                    **os.environ,
                    "OPENFOLD_CACHE": str(weights_dir),
                    "OPENFOLD_CACHE_DIR": str(weights_dir),
                    "XDG_CACHE_HOME": str(weights_dir / ".cache"),
                }
                cmd = build_openfold3_cmd(qfile, out_dir, args.diffusion_samples, args.msa_mode)
            else:
                ffile = in_dir / f"{cid}.fasta"
                ffile.write_text(_build_chai1_fasta(r), encoding="utf-8")
                env = {**os.environ, "CHAI_DOWNLOADS_DIR": str(weights_dir)}
                msa_dir = msa_root / "chai1" if args.msa_mode == "cpu_cached" else None
                cmd = build_chai1_cmd(ffile, out_dir, msa_dir=msa_dir, msa_mode=args.msa_mode)

            print(f"[{idx}] Running pure-GPU {args.model} on Lightning AI for {cid}...")
            subprocess.run(cmd, env=env, check=True, timeout=args.per_complex_timeout)
            valid = validate_outputs(out_dir, args.model)
            sync_and_flag(
                conf_path,
                remote_root,
                out_dir,
                f"{args.model}/{cid}",
                {
                    "complex_id": cid,
                    "model": args.model,
                    "runner": "lightning_gpu_companion_v2.4",
                    "msa_mode": args.msa_mode,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "n_struct_files": len(valid),
                    "total_bytes": sum(p.stat().st_size for p in valid),
                },
            )
            consecutive_failures = 0
            print(f"[{idx}] DONE {cid} ({len(valid)} structs)")
        except Exception as exc:
            consecutive_failures += 1
            print(f"[{idx}] FAIL {cid} ({consecutive_failures}/{args.max_consecutive_failures}): {exc}")
            if consecutive_failures >= args.max_consecutive_failures:
                raise SystemExit(
                    f"[CIRCUIT BREAKER] Aborting Lightning GPU run after {consecutive_failures} consecutive failures."
                ) from exc
        finally:
            shutil.rmtree(in_dir, ignore_errors=True)
            shutil.rmtree(out_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prep_cpu", "fold"], default="fold")
    ap.add_argument("--model", choices=["chai1", "openfold3"], default="chai1")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--start_idx", type=int, default=0)
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--msa_mode", choices=["cpu_cached", "inline_server"], default="cpu_cached")
    ap.add_argument("--diffusion_samples", type=int, default=5)
    ap.add_argument("--weights_dir", default="./weights")
    ap.add_argument("--msa_cache_dir", default="./msa_cache")
    ap.add_argument("--rclone_conf", default="")
    ap.add_argument("--rclone_remote", default="")
    ap.add_argument("--per_complex_timeout", type=int, default=900, help="Hard timeout (sec) per complex on GPU")
    ap.add_argument("--max_consecutive_failures", type=int, default=3, help="Circuit breaker after N consecutive failures")
    ap.add_argument("--max_runtime_minutes", type=int, default=165, help="Soft stop before burning studio budget")
    ap.add_argument("--skip_gpu_check", action="store_true")
    args = ap.parse_args()

    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[args.start_idx : args.start_idx + args.limit]
    if not rows:
        raise ValueError(f"No rows found for slice [{args.start_idx}:{args.start_idx + args.limit}]")

    conf_path, remote_root, cleanup_conf = resolve_rclone(args.rclone_conf, args.rclone_remote)
    try:
        weights_dir = Path(args.weights_dir).resolve() / args.model
        msa_root = Path(args.msa_cache_dir).resolve()
        if args.mode == "prep_cpu":
            run_prep_cpu_mode(args, conf_path, remote_root, weights_dir, msa_root, rows)
        else:
            run_fold_mode(args, conf_path, remote_root, weights_dir, msa_root, rows)
    finally:
        if cleanup_conf and os.path.exists(conf_path):
            os.remove(conf_path)


if __name__ == "__main__":
    main()
