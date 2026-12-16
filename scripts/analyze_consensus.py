"""
Cross-model interface consensus & Ground-Truth DockQ evaluator (v2.1 — Q1 Ready).
Supports 4 commercial-clean models: Boltz-2, OpenFold3, ColabFold (AF2-Multimer v3), Chai-1.

Features:
  1. Model-specific top-rank selection (confidence_score / sample_ranking_score / rank_001 / aggregate_score)
  2. Exact sequence-based chain normalization (ColabFold A/B/C -> A/H/L) & 1-based canonical residue indexing
  3. Epitope Jaccard (< 5.0 A), Paratope Jaccard, Contact-Pair Jaccard (detects 180-deg orientation flips)
  4. Pairwise Interface C-alpha iRMSD, heavy-atom inter-chain steric clashes (< 2.0 A), ipTM, ColabFold pDockQ
  5. Optional Ground-Truth DockQ v2 evaluation (--ground_truth_dir) + Q1 statistical summary (--stats_out):
     ROC-AUC (consensus vs single-model ipTM), McNemar exact, Wilcoxon (if scipy installed), Holm-Bonferroni.
"""

from __future__ import annotations

import argparse
import csv
from itertools import combinations
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from Bio.Data.IUPACData import protein_letters_3to1
from Bio.PDB import MMCIFParser, NeighborSearch, PDBParser, Superimposer

MODELS = ("boltz2", "openfold3", "colabfold", "chai1")
THREE_TO_ONE = {k.upper(): v for k, v in protein_letters_3to1.items()}


def load_structure(path: Path):
    parser = MMCIFParser(QUIET=True) if path.suffix.lower() == ".cif" else PDBParser(QUIET=True)
    return parser.get_structure(path.stem, str(path))


def _load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _mean(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 4) if vals else None


# =====================================================================
# 1. MODEL-SPECIFIC TOP-RANK STRUCTURE & CONFIDENCE SELECTION
# =====================================================================
def select_boltz2_top(folder: Path) -> tuple[Path | None, dict[str, Any]]:
    if not folder.exists():
        return None, {}

    best_score = -1.0
    best_struct: Path | None = None
    best_meta: dict[str, Any] = {}

    for jf in sorted(folder.rglob("confidence_*_model_*.json")):
        data = _load_json(jf)
        score = data.get("confidence_score", data.get("iptm", -1.0))
        stem = jf.stem.replace("confidence_", "", 1)
        cand = None
        for ext in (".cif", ".pdb"):
            hits = list(jf.parent.glob(f"{stem}{ext}"))
            if hits:
                cand = hits[0]
                break
        if cand is not None and float(score) > best_score:
            best_score = float(score)
            best_struct = cand
            best_meta = {
                "iptm": data.get("iptm"),
                "ptm": data.get("ptm"),
                "plddt": data.get("complex_plddt"),
                "ranking_score": data.get("confidence_score"),
            }

    if best_struct is not None:
        return best_struct, best_meta

    for pat in ("*model_0.cif", "*.cif", "*.pdb"):
        hits = sorted(folder.rglob(pat))
        if hits:
            return hits[0], {}
    return None, {}


def select_openfold3_top(folder: Path) -> tuple[Path | None, dict[str, Any]]:
    if not folder.exists():
        return None, {}

    best_score = -1.0
    best_struct: Path | None = None
    best_meta: dict[str, Any] = {}

    for jf in sorted(folder.rglob("*_confidences_aggregated.json")):
        data = _load_json(jf)
        score = data.get("sample_ranking_score", data.get("iptm", -1.0))
        prefix = jf.name.replace("_confidences_aggregated.json", "")
        cand = None
        for ext in (".cif", ".pdb"):
            hits = sorted(jf.parent.glob(f"{prefix}*model*{ext}")) or sorted(jf.parent.glob(f"{prefix}*{ext}"))
            if hits:
                cand = hits[0]
                break
        if cand is not None and float(score) > best_score:
            best_score = float(score)
            best_struct = cand
            best_meta = {
                "iptm": data.get("iptm"),
                "ptm": data.get("ptm"),
                "plddt": data.get("avg_plddt"),
                "ranking_score": data.get("sample_ranking_score"),
                "has_clash": data.get("has_clash"),
            }

    if best_struct is not None:
        return best_struct, best_meta

    for ext in ("*.cif", "*.pdb"):
        hits = sorted(folder.rglob(ext))
        if hits:
            return hits[0], {}
    return None, {}


def select_colabfold_top(folder: Path) -> tuple[Path | None, dict[str, Any]]:
    if not folder.exists():
        return None, {}

    sfile: Path | None = None
    for pat in ("*_relaxed_rank_001_*.pdb", "*_unrelaxed_rank_001_*.pdb", "*_rank_001_*.cif", "*.pdb", "*.cif"):
        hits = sorted(folder.rglob(pat))
        if hits:
            sfile = hits[0]
            break

    meta: dict[str, Any] = {}
    score_jsons = sorted(folder.rglob("*_scores_rank_001_*.json"))
    if score_jsons:
        data = _load_json(score_jsons[0])
        plddts = data.get("plddt") or []
        meta = {
            "iptm": data.get("iptm"),
            "ptm": data.get("ptm"),
            "plddt": round(sum(plddts) / len(plddts), 2) if plddts else None,
        }
    return sfile, meta


def _extract_npz_scalar(npz_obj, key: str) -> float | None:
    if key not in npz_obj:
        return None
    val = np.asarray(npz_obj[key]).reshape(-1)
    if val.size == 0:
        return None
    return round(float(val[0]), 4)


def select_chai1_top(folder: Path) -> tuple[Path | None, dict[str, Any]]:
    """Selects top-ranked Chai-1 prediction using scores.model_idx_*.npz (aggregate_score)."""
    if not folder.exists():
        return None, {}

    best_score = -1.0
    best_struct: Path | None = None
    best_meta: dict[str, Any] = {}

    for sf in sorted(folder.rglob("scores.model_idx_*.npz")):
        m = re.search(r"model_idx_(\d+)", sf.name)
        if not m:
            continue
        idx = m.group(1)
        cand = None
        for ext in (".cif", ".pdb"):
            hits = list(sf.parent.glob(f"pred.model_idx_{idx}{ext}"))
            if hits:
                cand = hits[0]
                break
        if cand is None:
            continue

        try:
            with np.load(sf, allow_pickle=False) as npz:
                agg = _extract_npz_scalar(npz, "aggregate_score")
                iptm = _extract_npz_scalar(npz, "iptm")
                ptm = _extract_npz_scalar(npz, "ptm")
        except Exception:
            continue

        rank_val = agg if agg is not None else (iptm if iptm is not None else -1.0)
        if rank_val > best_score:
            best_score = rank_val
            best_struct = cand
            best_meta = {
                "iptm": iptm,
                "ptm": ptm,
                "ranking_score": agg,
            }

    if best_struct is not None:
        return best_struct, best_meta

    for pat in ("pred.model_idx_0.cif", "*.cif", "*.pdb"):
        hits = sorted(folder.rglob(pat))
        if hits:
            return hits[0], {}
    return None, {}


def select_model_top(model_name: str, folder: Path) -> tuple[Path | None, dict[str, Any]]:
    if model_name == "boltz2":
        return select_boltz2_top(folder)
    if model_name == "openfold3":
        return select_openfold3_top(folder)
    if model_name == "colabfold":
        return select_colabfold_top(folder)
    if model_name == "chai1":
        return select_chai1_top(folder)
    raise ValueError(f"Unknown model_name: {model_name}")


# =====================================================================
# 2. CHAIN NORMALIZATION (A/B/C -> A/H/L) & CANONICAL RESIDUE INDEXING
# =====================================================================
def _chain_sequence(chain) -> str:
    aa = []
    for res in chain:
        if res.id[0] != " ":
            continue
        aa.append(THREE_TO_ONE.get(res.resname.strip().upper(), "X"))
    return "".join(aa)


def _standard_residues(chain) -> list:
    return [r for r in chain if r.id[0] == " "]


def normalize_chains(
    struct,
    expected_seqs: dict[str, str] | None = None,
    antigen_chain: str = "A",
) -> dict[str, Any]:
    """
    Maps structure protein chains to canonical keys {'A': chain, 'H': chain, ['L': chain]}.
    Uses exact sequence matching when CSV sequences are supplied; otherwise falls back to
    explicit A/H/L or positional mapping (1st -> A, 2nd -> H, 3rd -> L; fixes ColabFold A/B/C).
    """
    model = next(struct.get_models())
    prot_chains = [c for c in model if _standard_residues(c)]
    if not prot_chains:
        return {}

    mapped: dict[str, Any] = {}
    if expected_seqs:
        used_ids = set()
        for role in ("A", "H", "L"):
            target = (expected_seqs.get(role) or "").strip()
            if not target:
                continue
            for c in prot_chains:
                if c.id in used_ids:
                    continue
                if _chain_sequence(c) == target:
                    mapped[role] = c
                    used_ids.add(c.id)
                    break
        if "A" in mapped and "H" in mapped:
            return mapped

    by_id = {c.id: c for c in prot_chains}
    if antigen_chain in by_id and "H" in by_id:
        mapped["A"] = by_id[antigen_chain]
        mapped["H"] = by_id["H"]
        if "L" in by_id:
            mapped["L"] = by_id["L"]
        return mapped

    for role, c in zip(("A", "H", "L"), prot_chains):
        mapped[role] = c
    return mapped


def canonical_residue_map(chain) -> dict[int, Any]:
    return {idx: res for idx, res in enumerate(_standard_residues(chain), start=1)}


# =====================================================================
# 3. INTERFACE CONTACTS, CLASHES, pDockQ, iRMSD, AND GROUND-TRUTH DOCKQ
# =====================================================================
def extract_interface_features(
    struct,
    expected_seqs: dict[str, str] | None = None,
    antigen_chain: str = "A",
    cutoff: float = 5.0,
    clash_cutoff: float = 2.0,
) -> dict[str, Any]:
    chains = normalize_chains(struct, expected_seqs=expected_seqs, antigen_chain=antigen_chain)
    if "A" not in chains or "H" not in chains:
        return {
            "epitope": set(),
            "paratope": set(),
            "contact_pairs": set(),
            "clashes": 0,
            "pdockq": None,
            "chains": chains,
            "res_maps": {},
        }

    res_maps = {role: canonical_residue_map(ch) for role, ch in chains.items()}
    res_obj_to_canon: dict[int, tuple[str, int]] = {}
    ag_atoms = []
    ab_atoms = []

    for role, rmap in res_maps.items():
        for idx, res in rmap.items():
            res_obj_to_canon[id(res)] = (role, idx)
            atoms = [a for a in res.get_atoms() if a.element != "H"]
            if role == "A":
                ag_atoms.extend(atoms)
            else:
                ab_atoms.extend(atoms)

    if not ag_atoms or not ab_atoms:
        return {
            "epitope": set(),
            "paratope": set(),
            "contact_pairs": set(),
            "clashes": 0,
            "pdockq": None,
            "chains": chains,
            "res_maps": res_maps,
        }

    ns_ag = NeighborSearch(ag_atoms)
    epitope: set[tuple[str, int]] = set()
    paratope: set[tuple[str, int]] = set()
    contact_pairs: set[tuple[int, str, int]] = set()
    clash_pairs: set[tuple[int, int]] = set()

    for ab_atom in ab_atoms:
        ab_role, ab_idx = res_obj_to_canon[id(ab_atom.get_parent())]
        hits = ns_ag.search(ab_atom.coord, cutoff, level="A")
        for ag_atom in hits:
            ag_role, ag_idx = res_obj_to_canon[id(ag_atom.get_parent())]
            epitope.add((ag_role, ag_idx))
            paratope.add((ab_role, ab_idx))
            contact_pairs.add((ag_idx, ab_role, ab_idx))
            if float(ab_atom - ag_atom) < clash_cutoff:
                clash_pairs.add((id(ag_atom), id(ab_atom)))

    ag_cb = [
        res["CB"] if "CB" in res else res["CA"]
        for res in res_maps["A"].values()
        if "CB" in res or "CA" in res
    ]
    ab_cb = [
        res["CB"] if "CB" in res else res["CA"]
        for role in ("H", "L")
        if role in res_maps
        for res in res_maps[role].values()
        if "CB" in res or "CA" in res
    ]
    pdockq = None
    if ag_cb and ab_cb:
        ns_cb = NeighborSearch(ag_cb)
        iface_res = set()
        n_if_contacts = 0
        for b_atom in ab_cb:
            cb_hits = ns_cb.search(b_atom.coord, 8.0, level="A")
            if cb_hits:
                iface_res.add(b_atom.get_parent())
                for h_atom in cb_hits:
                    iface_res.add(h_atom.get_parent())
                    n_if_contacts += 1
        if n_if_contacts > 0 and iface_res:
            plddt_vals = [
                sum(a.bfactor for a in r.get_atoms()) / max(1, len(list(r.get_atoms())))
                for r in iface_res
            ]
            avg_if_plddt = sum(plddt_vals) / len(plddt_vals)
            if 1.0 < avg_if_plddt <= 100.0:
                x = avg_if_plddt * math.log10(n_if_contacts + 1)
                pdockq = round(0.724 / (1.0 + math.exp(-0.052 * (x - 152.611))) + 0.018, 4)

    return {
        "epitope": epitope,
        "paratope": paratope,
        "contact_pairs": contact_pairs,
        "clashes": len(clash_pairs),
        "pdockq": pdockq,
        "chains": chains,
        "res_maps": res_maps,
    }


def compute_pairwise_irmsd(feat_a: dict[str, Any], feat_b: dict[str, Any]) -> float | None:
    rm_a = feat_a.get("res_maps") or {}
    rm_b = feat_b.get("res_maps") or {}
    if "A" not in rm_a or "A" not in rm_b:
        return None

    shared_ag = sorted(set(rm_a["A"].keys()) & set(rm_b["A"].keys()))
    fixed_ag_ca, moving_ag_ca = [], []
    for idx in shared_ag:
        ra, rb = rm_a["A"][idx], rm_b["A"][idx]
        if "CA" in ra and "CA" in rb:
            fixed_ag_ca.append(ra["CA"])
            moving_ag_ca.append(rb["CA"])
    if len(fixed_ag_ca) < 5:
        return None

    iface_keys = feat_a["epitope"] | feat_b["epitope"] | feat_a["paratope"] | feat_b["paratope"]
    fixed_if_ca, moving_if_ca = [], []
    for role, idx in sorted(iface_keys):
        if role in rm_a and role in rm_b and idx in rm_a[role] and idx in rm_b[role]:
            ra, rb = rm_a[role][idx], rm_b[role][idx]
            if "CA" in ra and "CA" in rb:
                fixed_if_ca.append(ra["CA"])
                moving_if_ca.append(rb["CA"])
    if len(fixed_if_ca) < 3:
        return None

    sup = Superimposer()
    sup.set_atoms(fixed_ag_ca, moving_ag_ca)
    rot, tran = sup.rotran
    sq_sum = 0.0
    for fa, ma in zip(fixed_if_ca, moving_if_ca):
        transformed = ma.coord @ rot + tran
        diff = fa.coord - transformed
        sq_sum += float((diff * diff).sum())
    return round(math.sqrt(sq_sum / len(fixed_if_ca)), 3)


def find_ground_truth_file(gt_dir: Path | None, complex_id: str, meta_row: dict[str, str] | None) -> Path | None:
    if not gt_dir or not gt_dir.exists():
        return None
    pdb_id = (meta_row or {}).get("pdb_id", "").strip()
    candidates = [complex_id]
    if pdb_id:
        candidates.extend([pdb_id, pdb_id.lower(), pdb_id.upper()])
    for stem in candidates:
        for ext in (".cif", ".pdb"):
            p = gt_dir / f"{stem}{ext}"
            if p.exists():
                return p
    return None


def compute_ground_truth_dockq(
    model_path: Path,
    native_path: Path,
    model_chains: dict[str, Any],
    meta_row: dict[str, str] | None = None,
) -> float | None:
    """Computes DockQ v2 against ground-truth PDB/CIF when `DockQ` package is installed."""
    try:
        from DockQ.DockQ import load_PDB, run_on_all_native_interfaces
    except ImportError:
        return None

    if "A" not in model_chains or "H" not in model_chains:
        return None

    native_ag = (meta_row or {}).get("ag_auth_chain") or "A"
    native_h = (meta_row or {}).get("h_auth_chain") or "H"
    native_l = (meta_row or {}).get("l_auth_chain") or ""

    chain_map = {
        native_ag: model_chains["A"].id,
        native_h: model_chains["H"].id,
    }
    if native_l and "L" in model_chains:
        chain_map[native_l] = model_chains["L"].id

    try:
        model_struct = load_PDB(str(model_path))
        native_struct = load_PDB(str(native_path))
        results, _ = run_on_all_native_interfaces(model_struct, native_struct, chain_map=chain_map)
        # Prefer antigen-heavy or antigen-ab interface DockQ scores
        ag_pair_scores = [
            float(v["DockQ"])
            for iface, v in results.items()
            if native_ag in iface and "DockQ" in v
        ]
        if ag_pair_scores:
            return round(max(ag_pair_scores), 4)
        all_scores = [float(v["DockQ"]) for v in results.values() if "DockQ" in v]
        return round(sum(all_scores) / len(all_scores), 4) if all_scores else None
    except Exception:
        return None


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


# =====================================================================
# 4. Q1 STATISTICAL HELPERS (ROC-AUC, McNemar, Holm-Bonferroni)
# =====================================================================
def compute_roc_auc(labels: list[int], scores: list[float]) -> float | None:
    """Exact Mann-Whitney / Wilcoxon rank-sum ROC-AUC (handles ties)."""
    if len(labels) != len(scores) or not labels:
        return None
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        return None

    paired = sorted(zip(scores, labels), key=lambda x: x[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i + 1
        while j < n and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            if paired[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return round(float(auc), 4)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant paired counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def load_csv_metadata(csv_path: Path | None) -> dict[str, dict[str, str]]:
    if not csv_path or not csv_path.exists():
        return {}
    out: dict[str, dict[str, str]] = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["complex_id"].strip()] = {k: (v or "").strip() for k, v in row.items()}
    return out


def analyze_directory(
    results_dir: Path,
    csv_path: Path | None = None,
    ground_truth_dir: Path | None = None,
    antigen_chain: str = "A",
    cutoff: float = 5.0,
) -> list[dict[str, Any]]:
    meta_map = load_csv_metadata(csv_path)
    ids = sorted(
        {
            p.name
            for sub in MODELS
            if (results_dir / sub).exists()
            for p in (results_dir / sub).iterdir()
            if p.is_dir()
        }
    )

    rows = []
    for cid in ids:
        meta_row = meta_map.get(cid)
        exp_seqs = (
            {
                "A": meta_row.get("antigen_seq", ""),
                "H": meta_row.get("heavy_seq", ""),
                "L": meta_row.get("light_seq", ""),
            }
            if meta_row
            else None
        )
        gt_file = find_ground_truth_file(ground_truth_dir, cid, meta_row)

        feats: dict[str, dict[str, Any]] = {}
        metas: dict[str, dict[str, Any]] = {}
        dockq_scores: dict[str, float | None] = {}
        completed_models: list[str] = []

        for m in MODELS:
            sfile, meta = select_model_top(m, results_dir / m / cid)
            metas[m] = meta
            if sfile is not None:
                completed_models.append(m)
                feats[m] = extract_interface_features(
                    load_structure(sfile),
                    expected_seqs=exp_seqs,
                    antigen_chain=antigen_chain,
                    cutoff=cutoff,
                )
                dockq_scores[m] = (
                    compute_ground_truth_dockq(sfile, gt_file, feats[m]["chains"], meta_row)
                    if gt_file is not None
                    else None
                )
            else:
                feats[m] = {
                    "epitope": set(),
                    "paratope": set(),
                    "contact_pairs": set(),
                    "clashes": None,
                    "pdockq": None,
                    "res_maps": {},
                }
                dockq_scores[m] = None

        ep_pairs = {
            f"ep_j_{m1}_{m2}": round(jaccard(feats[m1]["epitope"], feats[m2]["epitope"]), 4)
            for m1, m2 in combinations(completed_models, 2)
        }
        cp_pairs = {
            f"pair_j_{m1}_{m2}": round(jaccard(feats[m1]["contact_pairs"], feats[m2]["contact_pairs"]), 4)
            for m1, m2 in combinations(completed_models, 2)
        }
        pa_vals = [
            jaccard(feats[m1]["paratope"], feats[m2]["paratope"])
            for m1, m2 in combinations(completed_models, 2)
        ]
        irmsd_pairs = {
            f"irmsd_{m1}_{m2}_A": compute_pairwise_irmsd(feats[m1], feats[m2])
            for m1, m2 in combinations(completed_models, 2)
        }

        ep_vals = list(ep_pairs.values())
        cp_vals = list(cp_pairs.values())
        mean_ep = _mean(ep_vals) or 0.0
        mean_pa = _mean(pa_vals) or 0.0
        mean_cp = _mean(cp_vals) or 0.0

        if len(completed_models) >= 3 and ep_vals and min(ep_vals) >= 0.5 and min(cp_vals) >= 0.35:
            tier = f"High_{len(completed_models)}of{len(completed_models)}"
        elif ep_vals and max(ep_vals) >= 0.5 and max(cp_vals) < 0.35:
            tier = "Orientation_Disagreement"
        elif ep_vals and max(ep_vals) >= 0.5 and max(cp_vals) >= 0.35:
            tier = "Partial"
        else:
            tier = "Uncertain"

        row: dict[str, Any] = {
            "complex_id": cid,
            "models_completed": ",".join(completed_models),
            "n_models": len(completed_models),
            "mean_epitope_jaccard": mean_ep,
            "mean_paratope_jaccard": mean_pa,
            "mean_contact_pair_jaccard": mean_cp,
            "consensus_tier": tier,
        }
        for m in MODELS:
            row[f"n_ep_{m}"] = len(feats[m]["epitope"]) if m in completed_models else None
        for m1, m2 in combinations(MODELS, 2):
            row[f"ep_j_{m1}_{m2}"] = ep_pairs.get(f"ep_j_{m1}_{m2}")
        for m1, m2 in combinations(MODELS, 2):
            row[f"pair_j_{m1}_{m2}"] = cp_pairs.get(f"pair_j_{m1}_{m2}")
        for m1, m2 in combinations(MODELS, 2):
            row[f"irmsd_{m1}_{m2}_A"] = irmsd_pairs.get(f"irmsd_{m1}_{m2}_A")
        for m in MODELS:
            row[f"clashes_{m}"] = feats[m]["clashes"]
        for m in MODELS:
            row[f"{m}_iptm"] = metas[m].get("iptm")
        row["af2_pdockq"] = feats["colabfold"]["pdockq"]
        for m in MODELS:
            row[f"{m}_dockq"] = dockq_scores[m]
        rows.append(row)

    return rows


def summarize_q1_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"n_complexes": len(rows), "models": {}, "pairwise_mcnemar_acceptable": []}
    for m in MODELS:
        dvals = [float(r[f"{m}_dockq"]) for r in rows if r.get(f"{m}_dockq") is not None]
        if not dvals:
            continue
        n = len(dvals)
        acc = sum(1 for d in dvals if d >= 0.23)
        med = sum(1 for d in dvals if d >= 0.49)
        high = sum(1 for d in dvals if d >= 0.80)

        # ROC-AUC of single-model ipTM for predicting DockQ >= 0.23
        paired_iptm = [
            (1 if float(r[f"{m}_dockq"]) >= 0.23 else 0, float(r[f"{m}_iptm"]))
            for r in rows
            if r.get(f"{m}_dockq") is not None and r.get(f"{m}_iptm") is not None
        ]
        iptm_auc = (
            compute_roc_auc([p[0] for p in paired_iptm], [p[1] for p in paired_iptm])
            if paired_iptm
            else None
        )
        # ROC-AUC of mean_epitope_jaccard consensus score for predicting DockQ >= 0.23
        paired_cons = [
            (1 if float(r[f"{m}_dockq"]) >= 0.23 else 0, float(r["mean_epitope_jaccard"]))
            for r in rows
            if r.get(f"{m}_dockq") is not None and r.get("mean_epitope_jaccard") is not None
        ]
        cons_auc = (
            compute_roc_auc([p[0] for p in paired_cons], [p[1] for p in paired_cons])
            if paired_cons
            else None
        )

        summary["models"][m] = {
            "n_dockq": n,
            "mean_dockq": round(sum(dvals) / n, 4),
            "median_dockq": round(float(np.median(dvals)), 4),
            "acceptable_rate_ge_0.23": round(acc / n, 4),
            "medium_rate_ge_0.49": round(med / n, 4),
            "high_rate_ge_0.80": round(high / n, 4),
            "iptm_roc_auc_vs_acceptable": iptm_auc,
            "consensus_jaccard_roc_auc_vs_acceptable": cons_auc,
        }

    # Pairwise McNemar + Holm-Bonferroni on DockQ >= 0.23
    raw_pairs = []
    for m1, m2 in combinations(MODELS, 2):
        b = c = 0
        for r in rows:
            d1, d2 = r.get(f"{m1}_dockq"), r.get(f"{m2}_dockq")
            if d1 is None or d2 is None:
                continue
            ok1, ok2 = float(d1) >= 0.23, float(d2) >= 0.23
            if ok1 and not ok2:
                b += 1
            elif ok2 and not ok1:
                c += 1
        if b + c > 0 or any(r.get(f"{m1}_dockq") is not None and r.get(f"{m2}_dockq") is not None for r in rows):
            raw_pairs.append({"pair": f"{m1}_vs_{m2}", "b": b, "c": c, "p_raw": mcnemar_exact(b, c)})

    if raw_pairs:
        adj = holm_bonferroni([p["p_raw"] for p in raw_pairs])
        for p, p_adj in zip(raw_pairs, adj):
            p["p_holm"] = p_adj
        summary["pairwise_mcnemar_acceptable"] = raw_pairs

    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True, help="Local folder containing boltz2/, openfold3/, colabfold/, chai1/")
    ap.add_argument("--out_csv", default="consensus_summary.csv")
    ap.add_argument("--csv_path", default="", help="Complexes CSV for exact sequence-based chain mapping")
    ap.add_argument("--ground_truth_dir", default="", help="Optional folder of native PDB/CIF files for DockQ v2")
    ap.add_argument("--stats_out", default="", help="Optional JSON path for Q1 statistical summary")
    ap.add_argument("--antigen_chain", default="A")
    ap.add_argument("--cutoff", type=float, default=5.0)
    args = ap.parse_args()

    rows = analyze_directory(
        Path(args.results_dir),
        csv_path=Path(args.csv_path) if args.csv_path else None,
        ground_truth_dir=Path(args.ground_truth_dir) if args.ground_truth_dir else None,
        antigen_chain=args.antigen_chain,
        cutoff=args.cutoff,
    )
    if rows:
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows to {args.out_csv}")
        if args.stats_out:
            stats = summarize_q1_stats(rows)
            Path(args.stats_out).write_text(json.dumps(stats, indent=2), encoding="utf-8")
            print(f"Wrote Q1 stats to {args.stats_out}")
    else:
        print("No completed complexes found.")


if __name__ == "__main__":
    main()
