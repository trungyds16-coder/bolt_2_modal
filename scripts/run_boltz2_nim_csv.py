"""
NVIDIA BioNeMo NIM Boltz-2 Runner & Legacy Seed Importer (v2.5 — Unified Single-MSA SSoT).

Runs on GitHub Actions CPU (or local CPU) using free NVIDIA NIM credits:
  1. `--mode predict`:
       - Pulls unified canonical `msa_cache/chains/{sha}.a3m` from Drive FIRST (0 NVIDIA MSA credits!)
       - Converts `.a3m` offline -> Boltz-2 NIM JSON capped strictly <= 500 seqs (`NIM_GLOBAL_MAX_MSA_DEPTH`)
       - Only calls NVIDIA MSA-Search NIM if a chain `.a3m` is missing (unless `--strict_cached_msa`),
         then converts & exports the new `.a3m` back to Drive `msa_cache/chains/{sha}.a3m`
       - Calls NVIDIA Boltz-2 NIM (supports Fab, VHH without light chain, and N343 NAG-NAG-FUC glycan)
       - Writes `{cid}_model_{i}.cif` + `confidence_{cid}_model_{i}.json` (matching analyze_consensus.py)
       - Atomic two-phase upload to `{remote_root}/boltz2/{cid}/` + `done.flag`
  2. `--mode import_legacy_nim`:
       - Imports ONLY `--seed_subdir` (default `seed_42`, 5 samples for fair best-of-5 vs other models)
         from an existing NIM output folder (e.g. `02_predictions_v54_nim`) into `{remote_root}/boltz2/{cid}/`
         with verified `done.flag`.
"""

from __future__ import annotations

import argparse
import base64
import configparser
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any

import requests

BOLTZ2_URL = "https://health.api.nvidia.com/v1/biology/mit/boltz2/predict"
MSA_URL = "https://health.api.nvidia.com/v1/biology/colabfold/msa-search/predict"
NVCF_STATUS_URL = "https://api.nvcf.nvidia.com/v2/nvcf/pexec/status/{req_id}"


def _is_truthy(val: object) -> bool:
    return str(val or "").strip().lower() in {"1", "true", "yes", "y"}


def seq_hash(seq: str) -> str:
    return hashlib.sha256(seq.strip().encode("utf-8")).hexdigest()[:16]


def decode_rclone_conf(raw_conf: str) -> tuple[str, str]:
    """Parses raw or base64-encoded rclone INI config and detects Drive remote section name."""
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
        raise ValueError("RCLONE_CONF_TEXT / RCLONE_CONF has no valid [remote] section.")
    drive_secs = [s for s in sections if cp.get(s, "type", fallback="").strip().lower() == "drive"]
    detected = drive_secs[0] if drive_secs else sections[0]
    return txt.rstrip() + "\n", detected


def _write_rclone_conf() -> tuple[str, str]:
    raw = (os.environ.get("RCLONE_CONF_TEXT") or os.environ.get("RCLONE_CONF") or "").strip()
    if not raw:
        raise KeyError("Missing RCLONE_CONF_TEXT or RCLONE_CONF environment variable.")
    conf_txt, detected_remote = decode_rclone_conf(raw)
    fd, conf_path = tempfile.mkstemp(prefix="rclone_nim_", suffix=".conf")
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
    raise RuntimeError(f"rclone lsf failed for {rel_path}: {last_err}")


def validate_boltz2_outputs(local_dir: Path, min_bytes: int = 1024) -> list[Path]:
    cifs = [p for p in local_dir.rglob("*.cif") if p.is_file() and p.stat().st_size >= min_bytes]
    confs = [p for p in local_dir.rglob("confidence_*_model_*.json") if p.is_file() and p.stat().st_size > 10]
    if not cifs or not confs:
        raise RuntimeError(f"Incomplete Boltz-2 outputs in {local_dir}: {len(cifs)} cifs, {len(confs)} confs")
    return cifs


def sync_and_flag_remote(local_dir: Path, rel_subpath: str, metadata: dict) -> None:
    conf_path = None
    flag_path = None
    try:
        conf_path, remote_root = _write_rclone_conf()
        res1 = subprocess.run(
            ["rclone", "copy", str(local_dir), f"{remote_root}/{rel_subpath}", "--config", conf_path, "--exclude", "done.flag"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if res1.returncode != 0:
            raise RuntimeError(f"rclone copy failed (exit {res1.returncode}): {res1.stderr.strip()[:300]}")

        fd, flag_path = tempfile.mkstemp(prefix="done_", suffix=".flag")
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
            raise RuntimeError(f"rclone copyto done.flag failed (exit {res2.returncode}): {res2.stderr.strip()[:300]}")
    finally:
        _cleanup_rclone_conf(conf_path)
        if flag_path and os.path.exists(flag_path):
            try:
                os.remove(flag_path)
            except OSError:
                pass


# =====================================================================
# NVIDIA NIM MSA & BOLTZ-2 PAYLOAD HELPERS
# =====================================================================
def _extract_msa_dict(msa_resp: dict[str, Any]) -> dict[str, Any]:
    """Normalizes NVIDIA MSA-Search NIM response into Boltz-2 NIM `msa` schema (drops redundant `colabfold` key)."""
    alignments = msa_resp.get("alignments")
    if isinstance(alignments, dict) and alignments:
        out: dict[str, Any] = {}
        for db_name, fmt_map in alignments.items():
            if db_name.lower() == "colabfold" and len(alignments) > 1:
                continue
            if isinstance(fmt_map, dict):
                db_out: dict[str, Any] = {}
                for fmt_key, rec in fmt_map.items():
                    fk = fmt_key.lower()
                    if fk != "a3m":
                        continue
                    if isinstance(rec, dict) and "alignment" in rec:
                        db_out[fk] = {
                            "format": fk,
                            "alignment": rec["alignment"],
                            "rank": rec.get("rank", 0),
                        }
                    elif isinstance(rec, str):
                        db_out[fk] = {"format": fk, "alignment": rec, "rank": 0}
                if db_out:
                    out[db_name] = db_out
        if out:
            return out
    raise ValueError(f"Unrecognized MSA response schema. Keys: {list(msa_resp.keys())}")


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


def nim_msa_json_to_a3m(msa_dict: dict[str, Any], query_seq: str) -> str:
    """Converts NVIDIA MSA-Search NIM JSON into canonical single-chain `.a3m`."""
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


def a3m_to_nim_msa_dict(a3m_text: str, query_seq: str, max_seqs: int = 500) -> dict[str, Any]:
    """Converts unified `.a3m` into Boltz-2 NIM `msa` JSON capped strictly <= `max_seqs` (default 500)."""
    q_clean = query_seq.strip()
    if not q_clean:
        raise ValueError("query_seq must be non-empty")
    cap = max(1, int(max_seqs))
    records: list[tuple[str, str]] = [("101", q_clean)]
    seen = {q_clean}
    for hdr, hseq in parse_a3m_records(a3m_text):
        if len(records) >= cap:
            break
        aligned_cols = re.sub(r"[a-z]", "", hseq)
        if len(aligned_cols) != len(q_clean) or hseq in seen:
            continue
        seen.add(hseq)
        records.append((hdr, hseq))

    trimmed = "\n".join(f">{h}\n{s}" for h, s in records) + "\n"
    return {
        "Uniref30_2302": {
            "a3m": {
                "format": "a3m",
                "alignment": trimmed,
                "rank": 0,
            }
        }
    }


def build_nim_payload(
    row: dict[str, str],
    msa_map: dict[str, dict[str, Any]] | None = None,
    diffusion_samples: int = 5,
    sampling_steps: int = 200,
    recycling_steps: int = 6,
    step_scale: float = 1.638,
    without_potentials: bool = False,
) -> dict[str, Any]:
    """Builds Boltz-2 NIM JSON payload (supports Fab, VHH without light chain, and N343 NAG-NAG-FUC glycan)."""
    ag_seq = row["antigen_seq"].strip()
    hv_seq = row["heavy_seq"].strip()
    lt_seq = (row.get("light_seq") or "").strip()

    polymers = [
        {"id": "A", "molecule_type": "protein", "sequence": ag_seq},
        {"id": "H", "molecule_type": "protein", "sequence": hv_seq},
    ]
    if lt_seq:
        polymers.append({"id": "L", "molecule_type": "protein", "sequence": lt_seq})

    if msa_map:
        for p in polymers:
            seq_msa = msa_map.get(p["sequence"])
            if seq_msa:
                p["msa"] = seq_msa

    payload: dict[str, Any] = {
        "polymers": polymers,
        "recycling_steps": int(recycling_steps),
        "sampling_steps": int(sampling_steps),
        "diffusion_samples": int(diffusion_samples),
        "step_scale": float(step_scale),
        "without_potentials": bool(without_potentials),
    }

    if _is_truthy(row.get("glycan_n343")):
        site_idx = int(str(row.get("glycan_site_idx") or "11").strip())
        if site_idx < 1 or site_idx > len(ag_seq) or ag_seq[site_idx - 1] != "N":
            aa = ag_seq[site_idx - 1] if 1 <= site_idx <= len(ag_seq) else "OUT_OF_RANGE"
            raise ValueError(
                f"glycan_n343=true for {row.get('complex_id')} requires Asn ('N') at 1-based "
                f"glycan_site_idx={site_idx}, found '{aa}'"
            )
        payload["ligands"] = [
            {"id": "G1", "ccd": "NAG"},
            {"id": "G2", "ccd": "NAG"},
            {"id": "G3", "ccd": "FUC"},
        ]
        payload["constraints"] = [
            {
                "constraint_type": "bond",
                "atoms": [
                    {"id": "A", "residue_index": site_idx, "atom_name": "ND2"},
                    {"id": "G1", "residue_index": 1, "atom_name": "C1"},
                ],
            },
            {
                "constraint_type": "bond",
                "atoms": [
                    {"id": "G1", "residue_index": 1, "atom_name": "O4"},
                    {"id": "G2", "residue_index": 1, "atom_name": "C1"},
                ],
            },
            {
                "constraint_type": "bond",
                "atoms": [
                    {"id": "G1", "residue_index": 1, "atom_name": "O6"},
                    {"id": "G3", "residue_index": 1, "atom_name": "C1"},
                ],
            },
        ]
    return payload


def save_nim_outputs(out_dir: Path, cid: str, res: dict[str, Any], elapsed_sec: float) -> list[Path]:
    """Writes `{cid}_model_{i}.cif` and `confidence_{cid}_model_{i}.json` matching analyze_consensus.py."""
    out_dir.mkdir(parents=True, exist_ok=True)
    structures = res.get("structures") or []
    n_models = len(structures)
    if n_models == 0:
        raise RuntimeError(f"NIM response for {cid} returned 0 structures")

    def _pick(key: str, idx: int):
        arr = res.get(key)
        if isinstance(arr, list) and idx < len(arr):
            return arr[idx]
        return None

    def _pick_chain_metric(key: str, idx: int):
        val = res.get(key)
        if isinstance(val, list) and len(val) == n_models:
            return val[idx]
        return val

    for i in range(n_models):
        cif_text = structures[i].get("structure", "")
        if len(cif_text) < 100:
            raise RuntimeError(f"Empty .cif returned at model_{i} for {cid}")
        (out_dir / f"{cid}_model_{i}.cif").write_text(cif_text, encoding="utf-8")

        conf_obj = {
            "confidence_score": _pick("confidence_scores", i),
            "ptm": _pick("ptm_scores", i),
            "iptm": _pick("iptm_scores", i),
            "protein_iptm": _pick("protein_iptm_scores", i),
            "ligand_iptm": _pick("ligand_iptm_scores", i),
            "complex_plddt": _pick("complex_plddt_scores", i),
            "complex_iplddt": _pick("complex_iplddt_scores", i),
            "complex_pde": _pick("complex_pde_scores", i),
            "complex_ipde": _pick("complex_ipde_scores", i),
            "chains_ptm": _pick_chain_metric("chains_ptm_scores", i),
            "pair_chains_iptm": _pick_chain_metric("pair_chains_iptm_scores", i),
            "elapsed_sec_batch": round(elapsed_sec, 2),
            "source": "nvidia_nim_boltz2",
        }
        (out_dir / f"confidence_{cid}_model_{i}.json").write_text(
            json.dumps(conf_obj, indent=2),
            encoding="utf-8",
        )

    meta_only = {k: v for k, v in res.items() if k != "structures"}
    meta_only["elapsed_sec"] = round(elapsed_sec, 2)
    (out_dir / f"raw_nim_meta_{cid}.json").write_text(json.dumps(meta_only, indent=2), encoding="utf-8")
    return validate_boltz2_outputs(out_dir)


def _nim_post_with_retry(
    url: str,
    payload: dict[str, Any],
    api_key: str,
    label: str = "NIM",
    poll_seconds: int = 200,
    request_timeout: int = 240,
    max_poll_wait: int = 900,
    max_retries: int = 3,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "NVCF-POLL-SECONDS": str(poll_seconds),
    }
    last_err = ""
    for attempt in range(1, max_retries + 1):
        try:
            t0 = time.time()
            resp = requests.post(url, headers=headers, json=payload, timeout=request_timeout)
            req_id = None
            while resp.status_code == 202:
                if time.time() - t0 > max_poll_wait:
                    raise TimeoutError(f"[{label}] Exceeded {max_poll_wait}s async polling")
                req_id = resp.headers.get("nvcf-reqid") or resp.headers.get("NVCF-REQID") or req_id
                if not req_id:
                    raise RuntimeError(f"HTTP 202 missing nvcf-reqid header: {resp.text[:300]}")
                time.sleep(5)
                resp = requests.get(
                    NVCF_STATUS_URL.format(req_id=req_id),
                    headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
                    timeout=request_timeout,
                )
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (400, 401, 403, 404, 422):
                raise RuntimeError(f"[{label}] HTTP {resp.status_code} (fatal): {resp.text[:500]}")
            last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
            retry_after = resp.headers.get("Retry-After")
            wait_s = int(float(retry_after)) if retry_after and retry_after.replace(".", "", 1).isdigit() else min(60, 10 * attempt)
            print(f"  [Retry {attempt}/{max_retries}] {label}: {last_err} | sleeping {wait_s}s")
            time.sleep(max(1, wait_s))
        except RuntimeError:
            raise
        except Exception as exc:
            last_err = str(exc)[:300]
            wait_s = min(60, 5 * (2 ** (attempt - 1)))
            print(f"  [Retry {attempt}/{max_retries}] {label}: {last_err} | sleeping {wait_s}s")
            time.sleep(wait_s)
    raise RuntimeError(f"[{label}] Failed after {max_retries} attempts: {last_err}")


def _sync_unified_msa_chains(local_chains_dir: Path, direction: str) -> None:
    conf_path = None
    try:
        conf_path, remote_root = _write_rclone_conf()
        src = f"{remote_root}/msa_cache/chains" if direction == "pull" else str(local_chains_dir)
        dst = str(local_chains_dir) if direction == "pull" else f"{remote_root}/msa_cache/chains"
        subprocess.run(
            ["rclone", "copy", src, dst, "--config", conf_path, "--ignore-existing"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    finally:
        _cleanup_rclone_conf(conf_path)


def run_predict_mode(args) -> None:
    api_key = (os.environ.get("NVIDIA_API_KEY") or os.environ.get("NGC_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Missing NVIDIA_API_KEY (or NGC_API_KEY) environment variable.")

    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[args.start_idx : args.start_idx + args.limit]
    if not rows:
        raise ValueError(f"Empty slice start_idx={args.start_idx}, limit={args.limit}")

    msa_chains_dir = Path("/tmp/msa_chains_cache")
    msa_chains_dir.mkdir(parents=True, exist_ok=True)
    _sync_unified_msa_chains(msa_chains_dir, "pull")

    # Pre-filter pending complexes before loading/fetching MSAs
    pending_rows = []
    for r in rows:
        cid = r["complex_id"].strip()
        if remote_exists(f"boltz2/{cid}/done.flag"):
            print(f"[SKIP Boltz-2 NIM] {cid} already synced.")
        else:
            pending_rows.append(r)

    if not pending_rows:
        print("All complexes in slice already completed.")
        return

    # Deduplicate sequences across pending rows
    unique_seqs: dict[str, str] = {}
    for r in pending_rows:
        for col in ("antigen_seq", "heavy_seq", "light_seq"):
            s = (r.get(col) or "").strip()
            if s:
                unique_seqs[seq_hash(s)] = s

    msa_map: dict[str, dict[str, Any]] = {}
    reused_unified = 0
    fetched_nim = 0
    for h, seq in unique_seqs.items():
        a3m_path = msa_chains_dir / f"{h}.a3m"
        if a3m_path.exists() and a3m_path.stat().st_size > 10:
            a3m_text = a3m_path.read_text(encoding="utf-8")
            msa_map[seq] = a3m_to_nim_msa_dict(a3m_text, seq, max_seqs=args.max_msa_seqs)
            reused_unified += 1
            continue

        if args.strict_cached_msa:
            raise RuntimeError(
                f"Missing unified chain MSA msa_cache/chains/{h}.a3m (--strict_cached_msa is enabled). "
                "Run Modal `stage=msa_cpu` first!"
            )

        print(f"[MSA-Search NIM] Fetching missing chain MSA for {h} ({len(seq)} aa)...")
        msa_payload = {
            "sequence": seq,
            "e_value": 0.0001,
            "iterations": 1,
            "databases": ["Uniref30_2302", "colabfold_envdb_202108"],
            "max_msa_sequences": args.max_msa_seqs,
            "output_alignment_formats": ["a3m"],
        }
        raw = _nim_post_with_retry(MSA_URL, msa_payload, api_key, label=f"MSA:{h}")
        msa_dict = _extract_msa_dict(raw)
        unified_a3m = nim_msa_json_to_a3m(msa_dict, seq)
        a3m_path.write_text(unified_a3m, encoding="utf-8")
        _sync_unified_msa_chains(msa_chains_dir, "push")
        msa_map[seq] = a3m_to_nim_msa_dict(unified_a3m, seq, max_seqs=args.max_msa_seqs)
        fetched_nim += 1
        time.sleep(2.0)

    print(
        f"[Unified MSA Summary] unique_chains={len(unique_seqs)}, "
        f"reused_unified={reused_unified} (0 NIM credits), fetched_nim={fetched_nim}"
    )

    t_start = time.time()
    max_sec = args.max_runtime_minutes * 60 if args.max_runtime_minutes > 0 else 0
    failed = 0
    for idx, r in enumerate(pending_rows, start=1):
        if max_sec and (time.time() - t_start) > max_sec:
            print(f"[Soft Stop] Reached --max_runtime_minutes={args.max_runtime_minutes}; stopping cleanly.")
            break
        cid = r["complex_id"].strip()
        work_dir = Path(f"/tmp/nim_boltz2/{cid}")
        shutil.rmtree(work_dir, ignore_errors=True)
        try:
            payload = build_nim_payload(
                r,
                msa_map=msa_map,
                diffusion_samples=args.diffusion_samples,
                recycling_steps=args.recycling_steps,
            )
            t0 = time.time()
            res = _nim_post_with_retry(BOLTZ2_URL, payload, api_key, label=f"Boltz2:{cid}")
            elapsed = time.time() - t0
            valid = save_nim_outputs(work_dir, cid, res, elapsed)
            sync_and_flag_remote(
                work_dir,
                f"boltz2/{cid}",
                {
                    "complex_id": cid,
                    "model": "boltz2",
                    "runner": "nvidia_nim_csv",
                    "recycling_steps": args.recycling_steps,
                    "diffusion_samples": args.diffusion_samples,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "n_struct_files": len(valid),
                    "total_bytes": sum(p.stat().st_size for p in valid),
                },
            )
            print(f"[{idx}/{len(pending_rows)}] DONE {cid} ({elapsed:.1f}s, {len(valid)} cifs)")
        except Exception as exc:
            failed += 1
            print(f"[{idx}/{len(pending_rows)}] FAIL {cid}: {exc}")
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    if failed:
        raise SystemExit(f"NIM Boltz-2 batch had {failed} failed complexes.")


def run_import_legacy_mode(args) -> None:
    """Imports ONLY seed_42 (5 samples) from existing NIM Part A-E folder into AbAg_Consensus_42/boltz2/."""
    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[args.start_idx : args.start_idx + args.limit]

    for r in rows:
        cid = r["complex_id"].strip()
        if remote_exists(f"boltz2/{cid}/done.flag"):
            print(f"[SKIP import] {cid} already has done.flag")
            continue

        work_dir = Path(f"/tmp/nim_import/{cid}")
        shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        conf_path = None
        try:
            conf_path, remote_root = _write_rclone_conf()
            remote_name = remote_root.split(":", 1)[0]
            src_remote = f"{remote_name}:{args.legacy_remote_dir.strip('/')}/{cid}/{args.seed_subdir}"
            cmd = ["rclone", "copy", src_remote, str(work_dir), "--config", conf_path]
            if args.legacy_root_folder_id:
                cmd.extend(["--drive-root-folder-id", args.legacy_root_folder_id])
            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
            if res.returncode != 0:
                print(f"[WARN import] {cid}: rclone copy exit {res.returncode}: {res.stderr.strip()[:200]}")
                continue
            valid = validate_boltz2_outputs(work_dir)
            sync_and_flag_remote(
                work_dir,
                f"boltz2/{cid}",
                {
                    "complex_id": cid,
                    "model": "boltz2",
                    "runner": f"imported_legacy_nim_{args.seed_subdir}",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "n_struct_files": len(valid),
                    "total_bytes": sum(p.stat().st_size for p in valid),
                },
            )
            print(f"[IMPORTED] {cid} ({args.seed_subdir}, {len(valid)} cifs)")
        finally:
            _cleanup_rclone_conf(conf_path)
            shutil.rmtree(work_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["predict", "import_legacy_nim"], default="predict")
    ap.add_argument("--csv", required=True, help="Complexes CSV path")
    ap.add_argument("--start_idx", type=int, default=0)
    ap.add_argument("--limit", type=int, default=25)
    ap.add_argument("--diffusion_samples", type=int, default=5)
    ap.add_argument("--recycling_steps", type=int, default=6)
    ap.add_argument("--max_msa_seqs", type=int, default=500)
    ap.add_argument("--strict_cached_msa", action=argparse.BooleanOptionalAction, default=False, help="Require unified msa_cache/chains/{sha}.a3m without calling MSA-Search NIM")
    ap.add_argument("--max_runtime_minutes", type=int, default=300)
    ap.add_argument("--legacy_remote_dir", default="02_predictions_v54_nim")
    ap.add_argument("--legacy_root_folder_id", default="1_IaH_lIJRPF2tfBz_8Z6fmfQKJRJD7Hb")
    ap.add_argument("--seed_subdir", default="seed_42")
    args = ap.parse_args()

    if args.mode == "import_legacy_nim":
        run_import_legacy_mode(args)
    else:
        run_predict_mode(args)


if __name__ == "__main__":
    main()
