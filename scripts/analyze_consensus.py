"""
Cross-model interface consensus & Ground-Truth DockQ evaluator (v2.2 — Q1 Hardened).
Supports 4 commercial-clean models: Boltz-2, OpenFold3, ColabFold (AF2-Multimer v3), Chai-1.

Upgrades over v2.1:
  1. Safe float handling for null JSON scores.
  2. Carbohydrate HETATM glycan contact tracking (`glycan_contacts_{m}` for NAG/FUC/etc.).
  3. True CAPRI iRMSD (direct backbone N,CA,C,O superimposition of 10 A interface) +
     Epitope-aligned Paratope RMSD (immune to remote multidomain hinge motion).
  4. Merged Fab (H+L -> chain B) DockQ v2 evaluation handling mmCIF auth_asym_id cleanly.
  5. CA-only pDockQ B-factor lookup (immune to AMBER H-atom B-factor=0 artifact).
  6. High_4of4 + Majority_3of4 clique tiering.
  7. Complete Q1 statistical suite: ROC-AUC, PR-AUC, exact Sun & Xu DeLong test,
     paired bootstrap 95% CI, Wilcoxon signed-rank + Holm-Bonferroni, McNemar +
     Holm-Bonferroni, and stratified breakdowns (virus_family, ab_type, method, cdr_h3_bin).
"""

from __future__ import annotations

import argparse
import csv
from itertools import combinations
import json
import math
from pathlib import Path
import re
import tempfile
from typing import Any

import numpy as np
from Bio.Data.IUPACData import protein_letters_3to1
from Bio.PDB import MMCIFParser, NeighborSearch, PDBParser, Superimposer

MODELS = ("boltz2", "openfold3", "colabfold", "chai1")
THREE_TO_ONE = {k.upper(): v for k, v in protein_letters_3to1.items()}
GLYCAN_RESNAMES = {"NAG", "FUC", "MAN", "BMA", "GAL", "SIA", "NDG", "FUL"}


def load_structure(path: Path):
    parser = MMCIFParser(QUIET=True) if path.suffix.lower() == ".cif" else PDBParser(QUIET=True)
    return parser.get_structure(path.stem, str(path))


def _load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _safe_float(val: Any, default: float = -1.0) -> float:
    if val is None:
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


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
        raw_score = data.get("confidence_score")
        if raw_score is None:
            raw_score = data.get("iptm")
        score = _safe_float(raw_score, -1.0)
        stem = jf.stem.replace("confidence_", "", 1)
        cand = None
        for ext in (".cif", ".pdb"):
            hits = list(jf.parent.glob(f"{stem}{ext}"))
            if hits:
                cand = hits[0]
                break
        if cand is not None and score > best_score:
            best_score = score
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
        raw_score = data.get("sample_ranking_score")
        if raw_score is None:
            raw_score = data.get("iptm")
        score = _safe_float(raw_score, -1.0)
        prefix = jf.name.replace("_confidences_aggregated.json", "")
        cand = None
        for ext in (".cif", ".pdb"):
            hits = sorted(jf.parent.glob(f"{prefix}*model*{ext}")) or sorted(jf.parent.glob(f"{prefix}*{ext}"))
            if hits:
                cand = hits[0]
                break
        if cand is not None and score > best_score:
            best_score = score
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
    fval = float(val[0])
    if math.isnan(fval):
        return None
    return round(fval, 4)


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
    heavy_chain: str = "H",
    light_chain: str = "L",
) -> dict[str, Any]:
    """
    Maps structure protein chains to canonical keys {'A': chain, 'H': chain, ['L': chain]}.
    Uses exact sequence matching when CSV sequences are supplied; otherwise falls back to
    explicit auth chain IDs or positional mapping (1st -> A, 2nd -> H, 3rd -> L).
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
                cseq = _chain_sequence(c)
                if cseq == target or (len(cseq) >= 30 and cseq in target):
                    mapped[role] = c
                    used_ids.add(c.id)
                    break
        if "A" in mapped and "H" in mapped:
            return mapped

    by_id = {c.id: c for c in prot_chains}
    ag_primary = antigen_chain.split("|")[0].strip()
    if ag_primary in by_id and heavy_chain in by_id:
        mapped["A"] = by_id[ag_primary]
        mapped["H"] = by_id[heavy_chain]
        if light_chain and light_chain in by_id:
            mapped["L"] = by_id[light_chain]
        return mapped

    for role, c in zip(("A", "H", "L"), prot_chains):
        mapped[role] = c
    return mapped


def canonical_residue_map(chain) -> dict[int, Any]:
    return {idx: res for idx, res in enumerate(_standard_residues(chain), start=1)}


# =====================================================================
# 3. INTERFACE CONTACTS, GLYCANS, CLASHES, pDockQ, CAPRI iRMSD & DOCKQ
# =====================================================================
def extract_interface_features(
    struct,
    expected_seqs: dict[str, str] | None = None,
    antigen_chain: str = "A",
    cutoff: float = 5.0,
    clash_cutoff: float = 2.0,
    capri_iface_cutoff: float = 10.0,
) -> dict[str, Any]:
    chains = normalize_chains(struct, expected_seqs=expected_seqs, antigen_chain=antigen_chain)
    if "A" not in chains or "H" not in chains:
        return {
            "epitope": set(),
            "paratope": set(),
            "contact_pairs": set(),
            "iface_10a": set(),
            "clashes": 0,
            "glycan_contacts": 0,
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

    # Collect carbohydrate HETATM residues (NAG, FUC, MAN, etc.) across all chains
    model = next(struct.get_models())
    glycan_atoms = []
    glycan_atom_to_key: dict[int, tuple[str, int, str]] = {}
    for ch in model:
        for res in ch:
            if res.resname.strip().upper() in GLYCAN_RESNAMES:
                gkey = (ch.id, int(res.id[1]), res.resname.strip().upper())
                for a in res.get_atoms():
                    if a.element != "H":
                        glycan_atoms.append(a)
                        glycan_atom_to_key[id(a)] = gkey

    if not ag_atoms or not ab_atoms:
        return {
            "epitope": set(),
            "paratope": set(),
            "contact_pairs": set(),
            "iface_10a": set(),
            "clashes": 0,
            "glycan_contacts": 0,
            "pdockq": None,
            "chains": chains,
            "res_maps": res_maps,
        }

    search_radius = max(cutoff, capri_iface_cutoff)
    ns_ag = NeighborSearch(ag_atoms)
    epitope: set[tuple[str, int]] = set()
    paratope: set[tuple[str, int]] = set()
    contact_pairs: set[tuple[int, str, int]] = set()
    iface_10a: set[tuple[str, int]] = set()
    clash_pairs: set[tuple[int, int]] = set()

    for ab_atom in ab_atoms:
        ab_role, ab_idx = res_obj_to_canon[id(ab_atom.get_parent())]
        hits = ns_ag.search(ab_atom.coord, search_radius, level="A")
        for ag_atom in hits:
            ag_role, ag_idx = res_obj_to_canon[id(ag_atom.get_parent())]
            dist = float(ab_atom - ag_atom)
            if dist <= capri_iface_cutoff:
                iface_10a.add((ag_role, ag_idx))
                iface_10a.add((ab_role, ab_idx))
            if dist <= cutoff:
                epitope.add((ag_role, ag_idx))
                paratope.add((ab_role, ab_idx))
                contact_pairs.add((ag_idx, ab_role, ab_idx))
                if dist < clash_cutoff:
                    clash_pairs.add((id(ag_atom), id(ab_atom)))

    glycan_contact_pairs: set[tuple[str, int, tuple[str, int, str]]] = set()
    if glycan_atoms:
        ns_gly = NeighborSearch(glycan_atoms)
        for ab_atom in ab_atoms:
            ab_role, ab_idx = res_obj_to_canon[id(ab_atom.get_parent())]
            for ga in ns_gly.search(ab_atom.coord, cutoff, level="A"):
                glycan_contact_pairs.add((ab_role, ab_idx, glycan_atom_to_key[id(ga)]))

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
            plddt_vals = []
            for r in iface_res:
                if "CA" in r:
                    plddt_vals.append(float(r["CA"].bfactor))
                else:
                    hatoms = [a.bfactor for a in r.get_atoms() if a.element != "H"]
                    if hatoms:
                        plddt_vals.append(sum(hatoms) / len(hatoms))
            avg_if_plddt = sum(plddt_vals) / max(1, len(plddt_vals))
            if 1.0 < avg_if_plddt <= 100.0:
                x = avg_if_plddt * math.log10(n_if_contacts + 1)
                pdockq = round(0.724 / (1.0 + math.exp(-0.052 * (x - 152.611))) + 0.018, 4)

    return {
        "epitope": epitope,
        "paratope": paratope,
        "contact_pairs": contact_pairs,
        "iface_10a": iface_10a,
        "clashes": len(clash_pairs),
        "glycan_contacts": len(glycan_contact_pairs),
        "pdockq": pdockq,
        "chains": chains,
        "res_maps": res_maps,
    }


def compute_capri_pairwise_irmsd(feat_a: dict[str, Any], feat_b: dict[str, Any]) -> float | None:
    """
    True CAPRI-style pairwise iRMSD: superimposes backbone heavy atoms (N, CA, C, O;
    falls back to CA-only for synthetic tests) of the union 10 A interface directly.
    """
    rm_a = feat_a.get("res_maps") or {}
    rm_b = feat_b.get("res_maps") or {}
    if "A" not in rm_a or "A" not in rm_b:
        return None

    iface_keys = (
        feat_a.get("iface_10a")
        or (feat_a["epitope"] | feat_a["paratope"])
    ) | (
        feat_b.get("iface_10a")
        or (feat_b["epitope"] | feat_b["paratope"])
    )

    fixed_bb, moving_bb = [], []
    for role, idx in sorted(iface_keys):
        if role in rm_a and role in rm_b and idx in rm_a[role] and idx in rm_b[role]:
            ra, rb = rm_a[role][idx], rm_b[role][idx]
            for aname in ("N", "CA", "C", "O"):
                if aname in ra and aname in rb:
                    fixed_bb.append(ra[aname])
                    moving_bb.append(rb[aname])
    if len(fixed_bb) < 3:
        return None

    sup = Superimposer()
    sup.set_atoms(fixed_bb, moving_bb)
    return round(float(sup.rms), 3)


# Backwards-compatible alias
compute_pairwise_irmsd = compute_capri_pairwise_irmsd


def compute_epitope_aligned_paratope_rmsd(feat_a: dict[str, Any], feat_b: dict[str, Any]) -> float | None:
    """
    Superimposes shared epitope CA atoms (or Antigen CA if <4 epitope residues)
    and computes CA RMSD over shared paratope residues (immune to remote domain hinge motion).
    """
    rm_a = feat_a.get("res_maps") or {}
    rm_b = feat_b.get("res_maps") or {}
    if "A" not in rm_a or "A" not in rm_b:
        return None

    ep_shared = sorted((feat_a["epitope"] | feat_b["epitope"]))
    fixed_ep, moving_ep = [], []
    for role, idx in ep_shared:
        if role == "A" and idx in rm_a["A"] and idx in rm_b["A"]:
            ra, rb = rm_a["A"][idx], rm_b["A"][idx]
            if "CA" in ra and "CA" in rb:
                fixed_ep.append(ra["CA"])
                moving_ep.append(rb["CA"])

    if len(fixed_ep) < 4:
        fixed_ep, moving_ep = [], []
        for idx in sorted(set(rm_a["A"].keys()) & set(rm_b["A"].keys())):
            ra, rb = rm_a["A"][idx], rm_b["A"][idx]
            if "CA" in ra and "CA" in rb:
                fixed_ep.append(ra["CA"])
                moving_ep.append(rb["CA"])
    if len(fixed_ep) < 4:
        return None

    pa_shared = sorted(feat_a["paratope"] | feat_b["paratope"])
    fixed_pa, moving_pa = [], []
    for role, idx in pa_shared:
        if role in rm_a and role in rm_b and idx in rm_a[role] and idx in rm_b[role]:
            ra, rb = rm_a[role][idx], rm_b[role][idx]
            if "CA" in ra and "CA" in rb:
                fixed_pa.append(ra["CA"])
                moving_pa.append(rb["CA"])
    if len(fixed_pa) < 3:
        return None

    sup = Superimposer()
    sup.set_atoms(fixed_ep, moving_ep)
    rot, tran = sup.rotran
    sq_sum = 0.0
    for fa, ma in zip(fixed_pa, moving_pa):
        transformed = ma.coord @ rot + tran
        diff = fa.coord - transformed
        sq_sum += float((diff * diff).sum())
    return round(math.sqrt(sq_sum / len(fixed_pa)), 3)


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


def _write_merged_ab_ag_pdb(chains_dict: dict[str, Any], out_path: Path) -> None:
    """
    Writes a clean 2-chain PDB for CAPRI DockQ v2 evaluation:
      - Chain 'A': Antigen standard residues
      - Chain 'B': Merged Antibody (Heavy H followed by Light L with +1000 residue offset)
    """
    lines: list[str] = []
    serial = 1

    def write_chain(chain_obj, out_cid: str, res_offset: int = 0) -> None:
        nonlocal serial
        for idx, res in enumerate(_standard_residues(chain_obj), start=1):
            resseq = idx + res_offset
            resname = res.resname.strip()[:3].rjust(3)
            for atom in res:
                if atom.element == "H":
                    continue
                aname = atom.name.strip()
                aname_fmt = f"{aname:<4s}" if len(aname) == 4 else f" {aname:<3s}"
                x, y, z = atom.coord
                occ = float(atom.occupancy) if atom.occupancy is not None else 1.0
                bfac = float(atom.bfactor) if atom.bfactor is not None else 0.0
                elem = (atom.element or aname[0]).strip().upper()[:2].rjust(2)
                lines.append(
                    f"ATOM  {serial:5d} {aname_fmt} {resname} {out_cid}{resseq:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{bfac:6.2f}          {elem}"
                )
                serial += 1

    write_chain(chains_dict["A"], "A", res_offset=0)
    write_chain(chains_dict["H"], "B", res_offset=0)
    if "L" in chains_dict:
        write_chain(chains_dict["L"], "B", res_offset=1000)
    lines.append("END")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def compute_ground_truth_dockq(
    model_path: Path,
    native_path: Path,
    model_chains: dict[str, Any],
    meta_row: dict[str, str] | None = None,
) -> float | None:
    """
    Computes merged Fab (H+L -> chain B) vs Antigen (chain A) DockQ v2 against ground-truth PDB/CIF.
    Uses BioPython to parse mmCIF auth_asym_id cleanly before passing merged 2-chain PDBs to DockQ.
    """
    try:
        from DockQ.DockQ import load_PDB, run_on_all_native_interfaces
    except ImportError:
        return None

    if "A" not in model_chains or "H" not in model_chains:
        return None

    native_ag = (meta_row or {}).get("ag_auth_chain") or "A"
    native_h = (meta_row or {}).get("h_auth_chain") or "H"
    native_l = (meta_row or {}).get("l_auth_chain") or ""
    exp_seqs = (
        {
            "A": meta_row.get("antigen_seq", ""),
            "H": meta_row.get("heavy_seq", ""),
            "L": meta_row.get("light_seq", ""),
        }
        if meta_row
        else None
    )

    try:
        native_struct = load_structure(native_path)
        native_chains = normalize_chains(
            native_struct,
            expected_seqs=exp_seqs,
            antigen_chain=native_ag,
            heavy_chain=native_h,
            light_chain=native_l,
        )
        if "A" not in native_chains or "H" not in native_chains:
            print(f"[WARN DockQ] Missing A/H chains in native {native_path.name}")
            return None

        with tempfile.TemporaryDirectory(prefix="dockq_ab_") as td:
            m_pdb = Path(td) / "model_merged.pdb"
            n_pdb = Path(td) / "native_merged.pdb"
            _write_merged_ab_ag_pdb(model_chains, m_pdb)
            _write_merged_ab_ag_pdb(native_chains, n_pdb)
            model_d = load_PDB(str(m_pdb))
            native_d = load_PDB(str(n_pdb))
            results, _ = run_on_all_native_interfaces(
                model_d,
                native_d,
                chain_map={"A": "A", "B": "B"},
            )
            scores = [float(v["DockQ"]) for v in results.values() if "DockQ" in v]
            if not scores:
                print(f"[WARN DockQ] Empty interface result for {model_path.name} vs {native_path.name}")
                return None
            return round(scores[0], 4)
    except Exception as exc:
        print(f"[WARN DockQ] Failed for {model_path.name} vs {native_path.name}: {exc}")
        return None


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


# =====================================================================
# 4. Q1 STATISTICAL ENGINE (ROC/PR-AUC, DeLong, Bootstrap, Wilcoxon, McNemar)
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


def compute_pr_auc(labels: list[int], scores: list[float]) -> float | None:
    """Average Precision (PR-AUC) sorted descending by score with tie-safe grouping."""
    if len(labels) != len(scores) or not labels:
        return None
    n_pos = sum(1 for y in labels if y == 1)
    if n_pos == 0:
        return None

    paired = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    ap = 0.0
    prev_recall = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i + 1
        while j < n and paired[j][0] == paired[i][0]:
            j += 1
        for k in range(i, j):
            if paired[k][1] == 1:
                tp += 1
            else:
                fp += 1
        recall = tp / n_pos
        precision = tp / (tp + fp)
        ap += precision * (recall - prev_recall)
        prev_recall = recall
        i = j
    return round(float(ap), 4)


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    midranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        mid = 0.5 * (i + j - 1) + 1.0
        midranks[i:j] = mid
        i = j
    out = np.empty(n, dtype=float)
    out[order] = midranks
    return out


def delong_roc_test(
    labels: list[int],
    scores_a: list[float],
    scores_b: list[float],
) -> dict[str, float | None]:
    """
    Exact Sun & Xu (2014) fast DeLong paired test for comparing two ROC-AUCs
    (scores_a vs scores_b on the same labels).
    """
    y = np.asarray(labels, dtype=int)
    pos_idx = y == 1
    neg_idx = y == 0
    m = int(pos_idx.sum())
    n = int(neg_idx.sum())
    if m == 0 or n == 0:
        return {"auc_a": None, "auc_b": None, "delta_auc": None, "p_delong": None}

    preds = np.vstack([np.asarray(scores_a, dtype=float), np.asarray(scores_b, dtype=float)])
    pos_preds = preds[:, pos_idx]
    neg_preds = preds[:, neg_idx]
    k = 2
    tx = np.zeros((k, m))
    ty = np.zeros((k, n))
    tz = np.zeros((k, m + n))
    for r in range(k):
        tx[r] = _compute_midrank(pos_preds[r])
        ty[r] = _compute_midrank(neg_preds[r])
        tz[r] = _compute_midrank(np.concatenate([pos_preds[r], neg_preds[r]]))

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m

    sx = np.cov(v01) if m > 1 else np.zeros((2, 2))
    sy = np.cov(v10) if n > 1 else np.zeros((2, 2))
    cov = sx / m + sy / n
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    delta = float(aucs[0] - aucs[1])

    if var_diff <= 1e-15:
        p_val = 1.0 if abs(delta) <= 1e-12 else 0.0
    else:
        z = abs(delta) / math.sqrt(var_diff)
        p_val = math.erfc(z / math.sqrt(2.0))

    return {
        "auc_a": round(float(aucs[0]), 4),
        "auc_b": round(float(aucs[1]), 4),
        "delta_auc": round(delta, 4),
        "p_delong": round(min(1.0, max(0.0, p_val)), 6),
    }


def paired_bootstrap_delta_auc(
    labels: list[int],
    scores_a: list[float],
    scores_b: list[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float | None]:
    """Paired bootstrap 95% CI for delta_auc = AUC(scores_a) - AUC(scores_b)."""
    auc_a = compute_roc_auc(labels, scores_a)
    auc_b = compute_roc_auc(labels, scores_b)
    if auc_a is None or auc_b is None:
        return {"delta_auc": None, "ci95_low": None, "ci95_high": None}

    y = np.asarray(labels, dtype=int)
    sa = np.asarray(scores_a, dtype=float)
    sb = np.asarray(scores_b, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        aa = compute_roc_auc(yb.tolist(), sa[idx].tolist())
        ab = compute_roc_auc(yb.tolist(), sb[idx].tolist())
        if aa is not None and ab is not None:
            deltas.append(aa - ab)
    if not deltas:
        return {"delta_auc": round(auc_a - auc_b, 4), "ci95_low": None, "ci95_high": None}
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "delta_auc": round(auc_a - auc_b, 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
    }


def wilcoxon_signed_rank(x: list[float], y: list[float]) -> dict[str, float | int | None]:
    """Two-sided paired Wilcoxon signed-rank test on continuous paired observations."""
    diffs = [a - b for a, b in zip(x, y)]
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    n_nz = len(nonzero)
    med_diff = round(float(np.median(diffs)), 4) if diffs else None
    if n_nz == 0:
        return {"n": len(diffs), "n_nonzero": 0, "median_diff": med_diff, "p_raw": 1.0}

    try:
        from scipy.stats import wilcoxon

        res = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
        return {
            "n": len(diffs),
            "n_nonzero": n_nz,
            "median_diff": med_diff,
            "p_raw": round(float(res.pvalue), 6),
        }
    except Exception:
        pass

    abs_vals = np.asarray([abs(d) for d in nonzero], dtype=float)
    ranks = _compute_midrank(abs_vals)
    w_pos = float(sum(r for r, d in zip(ranks, nonzero) if d > 0))
    w_neg = float(sum(r for r, d in zip(ranks, nonzero) if d < 0))
    w_stat = min(w_pos, w_neg)

    mean_w = n_nz * (n_nz + 1) / 4.0
    # Tie correction
    _, counts = np.unique(abs_vals, return_counts=True)
    tie_term = sum(int(c) * (int(c) ** 2 - 1) for c in counts)
    var_w = (n_nz * (n_nz + 1) * (2 * n_nz + 1) - tie_term / 2.0) / 24.0
    if var_w <= 1e-12:
        p_val = 1.0
    else:
        z = (abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
        p_val = math.erfc(max(0.0, z) / math.sqrt(2.0))
    return {
        "n": len(diffs),
        "n_nonzero": n_nz,
        "median_diff": med_diff,
        "p_raw": round(min(1.0, max(0.0, p_val)), 6),
    }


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


def _largest_consensus_clique(
    completed_models: list[str],
    ep_pairs: dict[str, float],
    cp_pairs: dict[str, float],
) -> int:
    def pair_ok(a: str, b: str) -> bool:
        k1 = f"ep_j_{a}_{b}" if f"ep_j_{a}_{b}" in ep_pairs else f"ep_j_{b}_{a}"
        k2 = f"pair_j_{a}_{b}" if f"pair_j_{a}_{b}" in cp_pairs else f"pair_j_{b}_{a}"
        return ep_pairs.get(k1, 0.0) >= 0.5 and cp_pairs.get(k2, 0.0) >= 0.35

    best_k = 0
    for k in range(len(completed_models), 2, -1):
        for sub in combinations(completed_models, k):
            if all(pair_ok(m1, m2) for m1, m2 in combinations(sub, 2)):
                return k
    return best_k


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
                    "iface_10a": set(),
                    "clashes": None,
                    "glycan_contacts": None,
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
            f"irmsd_{m1}_{m2}_A": compute_capri_pairwise_irmsd(feats[m1], feats[m2])
            for m1, m2 in combinations(completed_models, 2)
        }
        pa_rmsd_pairs = {
            f"paratope_rmsd_{m1}_{m2}_A": compute_epitope_aligned_paratope_rmsd(feats[m1], feats[m2])
            for m1, m2 in combinations(completed_models, 2)
        }

        ep_vals = list(ep_pairs.values())
        cp_vals = list(cp_pairs.values())
        mean_ep = _mean(ep_vals) or 0.0
        mean_pa = _mean(pa_vals) or 0.0
        mean_cp = _mean(cp_vals) or 0.0

        clique_k = _largest_consensus_clique(completed_models, ep_pairs, cp_pairs)
        if len(completed_models) == 4 and clique_k == 4:
            tier = "High_4of4"
        elif len(completed_models) == 4 and clique_k == 3:
            tier = "Majority_3of4"
        elif len(completed_models) == 3 and clique_k == 3:
            tier = "High_3of3"
        elif ep_vals and max(ep_vals) >= 0.5 and max(cp_vals) < 0.35:
            tier = "Orientation_Disagreement"
        elif ep_vals and max(ep_vals) >= 0.5 and max(cp_vals) >= 0.35:
            tier = "Partial"
        else:
            tier = "Uncertain"

        row: dict[str, Any] = {
            "complex_id": cid,
            "virus_family": (meta_row or {}).get("virus_family", ""),
            "ab_type": (meta_row or {}).get("ab_type", ""),
            "method": (meta_row or {}).get("method", ""),
            "cdr_h3_bin": (meta_row or {}).get("cdr_h3_bin", ""),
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
        for m1, m2 in combinations(MODELS, 2):
            row[f"paratope_rmsd_{m1}_{m2}_A"] = pa_rmsd_pairs.get(f"paratope_rmsd_{m1}_{m2}_A")
        for m in MODELS:
            row[f"clashes_{m}"] = feats[m]["clashes"]
        for m in MODELS:
            row[f"glycan_contacts_{m}"] = feats[m]["glycan_contacts"]
        for m in MODELS:
            row[f"{m}_iptm"] = metas[m].get("iptm")
        row["af2_pdockq"] = feats["colabfold"]["pdockq"]
        for m in MODELS:
            row[f"{m}_dockq"] = dockq_scores[m]
        rows.append(row)

    return rows


def _stratified_dockq_summary(rows: list[dict[str, Any]], col: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        val = (r.get(col) or "").strip()
        if not val:
            continue
        groups.setdefault(val, []).append(r)

    out: dict[str, Any] = {}
    for gname, grows in sorted(groups.items()):
        per_model: dict[str, Any] = {}
        for m in MODELS:
            dvals = [float(r[f"{m}_dockq"]) for r in grows if r.get(f"{m}_dockq") is not None]
            if dvals:
                per_model[m] = {
                    "n": len(dvals),
                    "mean_dockq": round(sum(dvals) / len(dvals), 4),
                    "acceptable_rate": round(sum(1 for d in dvals if d >= 0.23) / len(dvals), 4),
                }
        out[gname] = {"n_complexes": len(grows), "models": per_model}
    return out


def summarize_q1_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "n_complexes": len(rows),
        "models": {},
        "pairwise_mcnemar_acceptable": [],
        "pairwise_wilcoxon_dockq": [],
        "stratified": {},
    }
    for m in MODELS:
        dvals = [float(r[f"{m}_dockq"]) for r in rows if r.get(f"{m}_dockq") is not None]
        if not dvals:
            continue
        n = len(dvals)
        acc = sum(1 for d in dvals if d >= 0.23)
        med = sum(1 for d in dvals if d >= 0.49)
        high = sum(1 for d in dvals if d >= 0.80)

        # Strict paired intersection with n_models >= 2 for fair consensus vs ipTM comparison
        paired_rows = [
            r
            for r in rows
            if (r.get("n_models") or 0) >= 2
            and r.get(f"{m}_dockq") is not None
            and r.get(f"{m}_iptm") is not None
            and r.get("mean_contact_pair_jaccard") is not None
        ]
        if paired_rows:
            labels = [1 if float(r[f"{m}_dockq"]) >= 0.23 else 0 for r in paired_rows]
            iptms = [float(r[f"{m}_iptm"]) for r in paired_rows]
            cp_j = [float(r["mean_contact_pair_jaccard"]) for r in paired_rows]
            ep_j = [float(r["mean_epitope_jaccard"]) for r in paired_rows]
            hybrid = [0.5 * ip + 0.5 * cp for ip, cp in zip(iptms, cp_j)]

            iptm_auc = compute_roc_auc(labels, iptms)
            iptm_pr = compute_pr_auc(labels, iptms)
            cp_auc = compute_roc_auc(labels, cp_j)
            cp_pr = compute_pr_auc(labels, cp_j)
            ep_auc = compute_roc_auc(labels, ep_j)
            hyb_auc = compute_roc_auc(labels, hybrid)
            delong_cp = delong_roc_test(labels, cp_j, iptms)
            boot_cp = paired_bootstrap_delta_auc(labels, cp_j, iptms)
            delong_hyb = delong_roc_test(labels, hybrid, iptms)
        else:
            iptm_auc = iptm_pr = cp_auc = cp_pr = ep_auc = hyb_auc = None
            delong_cp = boot_cp = delong_hyb = None

        summary["models"][m] = {
            "n_dockq": n,
            "n_paired_ge2models": len(paired_rows),
            "mean_dockq": round(sum(dvals) / n, 4),
            "median_dockq": round(float(np.median(dvals)), 4),
            "acceptable_rate_ge_0.23": round(acc / n, 4),
            "medium_rate_ge_0.49": round(med / n, 4),
            "high_rate_ge_0.80": round(high / n, 4),
            "iptm_roc_auc_vs_acceptable": iptm_auc,
            "iptm_pr_auc_vs_acceptable": iptm_pr,
            "contact_pair_jaccard_roc_auc": cp_auc,
            "contact_pair_jaccard_pr_auc": cp_pr,
            "epitope_jaccard_roc_auc": ep_auc,
            "hybrid_roc_auc": hyb_auc,
            "delong_contact_pair_vs_iptm": delong_cp,
            "bootstrap_95ci_contact_pair_vs_iptm": boot_cp,
            "delong_hybrid_vs_iptm": delong_hyb,
        }

    # Pairwise McNemar & Wilcoxon on DockQ + Holm-Bonferroni
    raw_mc = []
    raw_wx = []
    for m1, m2 in combinations(MODELS, 2):
        b = c = 0
        x_vals, y_vals = [], []
        for r in rows:
            d1, d2 = r.get(f"{m1}_dockq"), r.get(f"{m2}_dockq")
            if d1 is None or d2 is None:
                continue
            f1, f2 = float(d1), float(d2)
            x_vals.append(f1)
            y_vals.append(f2)
            ok1, ok2 = f1 >= 0.23, f2 >= 0.23
            if ok1 and not ok2:
                b += 1
            elif ok2 and not ok1:
                c += 1
        if x_vals:
            raw_mc.append({"pair": f"{m1}_vs_{m2}", "b": b, "c": c, "p_raw": mcnemar_exact(b, c)})
            wx = wilcoxon_signed_rank(x_vals, y_vals)
            raw_wx.append({"pair": f"{m1}_vs_{m2}", **wx})

    if raw_mc:
        adj_mc = holm_bonferroni([p["p_raw"] for p in raw_mc])
        for p, p_adj in zip(raw_mc, adj_mc):
            p["p_holm"] = p_adj
        summary["pairwise_mcnemar_acceptable"] = raw_mc

    if raw_wx:
        adj_wx = holm_bonferroni([p["p_raw"] for p in raw_wx])
        for p, p_adj in zip(raw_wx, adj_wx):
            p["p_holm"] = p_adj
        summary["pairwise_wilcoxon_dockq"] = raw_wx

    for col in ("virus_family", "ab_type", "method", "cdr_h3_bin"):
        strat = _stratified_dockq_summary(rows, col)
        if strat:
            summary["stratified"][col] = strat

    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True, help="Local folder containing boltz2/, openfold3/, colabfold/, chai1/")
    ap.add_argument("--out_csv", default="consensus_summary.csv")
    ap.add_argument("--csv_path", default="", help="Complexes CSV for exact sequence-based chain mapping & stratification")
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
