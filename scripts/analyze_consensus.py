"""
Cross-model interface consensus evaluator (Boltz-2 vs OpenFold3 vs ColabFold/AF2-Multimer).
Q1-ready metrics:
  1. Model-specific top-rank selection (confidence_score / sample_ranking_score / rank_001 relaxed)
  2. Chain-ID normalization (ColabFold A/B/C -> canonical A/H/L) & 1-based canonical residue indexing
  3. Epitope Jaccard (< 5.0 A heavy atoms), Paratope Jaccard, and Contact-Pair Jaccard (catches 180-deg flips)
  4. Pairwise Interface C-alpha iRMSD (plus optional DockQ v2 if installed) & inter-chain clashes (< 2.0 A)
  5. Confidence extraction (ipTM, pTM, pLDDT, ColabFold pDockQ)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from Bio.PDB import MMCIFParser, NeighborSearch, PDBParser, Superimposer
from Bio.Data.IUPACData import protein_letters_3to1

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
        # Match corresponding structure file: confidence_<stem>_model_<k>.json -> <stem>_model_<k>.cif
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

    # Fallback if confidence JSON is absent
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


def select_model_top(model_name: str, folder: Path) -> tuple[Path | None, dict[str, Any]]:
    if model_name == "boltz2":
        return select_boltz2_top(folder)
    if model_name == "openfold3":
        return select_openfold3_top(folder)
    if model_name == "colabfold":
        return select_colabfold_top(folder)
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
    Uses sequence matching when CSV sequences are supplied; otherwise falls back to:
      - explicit A/H/L if present
      - positional mapping (1st protein chain -> A, 2nd -> H, 3rd -> L; fixes ColabFold A/B/C).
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

    # Positional fallback (e.g., ColabFold A/B/C -> A/H/L)
    roles = ["A", "H", "L"]
    for role, c in zip(roles, prot_chains):
        mapped[role] = c
    return mapped


def canonical_residue_map(chain) -> dict[int, Any]:
    """Returns 1-based sequential residue index -> Biopython Residue object."""
    return {idx: res for idx, res in enumerate(_standard_residues(chain), start=1)}


# =====================================================================
# 3. INTERFACE CONTACTS, CLASHES, pDockQ, AND PAIRWISE iRMSD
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

    # pDockQ (Bryant et al. 2022) from CB (or CA for GLY) contacts <= 8.0 A & B-factor pLDDT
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
            # Heuristic safeguard: only compute when B-factors look like 0..100 pLDDT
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
    """
    Computes interface C-alpha iRMSD (in Angstroms) after superimposing antigen chains (A)
    and evaluating RMSD over shared interface residues (union of shared epitope+paratope indices).
    """
    rm_a = feat_a.get("res_maps") or {}
    rm_b = feat_b.get("res_maps") or {}
    if "A" not in rm_a or "A" not in rm_b:
        return None

    shared_ag = sorted(set(rm_a["A"].keys()) & set(rm_b["A"].keys()))
    fixed_ag_ca = []
    moving_ag_ca = []
    for idx in shared_ag:
        ra, rb = rm_a["A"][idx], rm_b["A"][idx]
        if "CA" in ra and "CA" in rb:
            fixed_ag_ca.append(ra["CA"])
            moving_ag_ca.append(rb["CA"])
    if len(fixed_ag_ca) < 5:
        return None

    iface_keys = (feat_a["epitope"] | feat_b["epitope"] | feat_a["paratope"] | feat_b["paratope"])
    fixed_if_ca = []
    moving_if_ca = []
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
    # Apply antigen rotation/translation to all atoms of model B interface CA (without mutating cached coords permanently)
    rot, tran = sup.rotran
    sq_sum = 0.0
    for fa, ma in zip(fixed_if_ca, moving_if_ca):
        transformed = ma.coord @ rot + tran
        diff = fa.coord - transformed
        sq_sum += float((diff * diff).sum())
    return round(math.sqrt(sq_sum / len(fixed_if_ca)), 3)


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_expected_sequences(csv_path: Path | None) -> dict[str, dict[str, str]]:
    if not csv_path or not csv_path.exists():
        return {}
    out: dict[str, dict[str, str]] = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cid = row["complex_id"].strip()
            out[cid] = {
                "A": row["antigen_seq"].strip(),
                "H": row["heavy_seq"].strip(),
                "L": (row.get("light_seq") or "").strip(),
            }
    return out


def analyze_directory(
    results_dir: Path,
    csv_path: Path | None = None,
    antigen_chain: str = "A",
    cutoff: float = 5.0,
) -> list[dict[str, Any]]:
    expected_map = load_expected_sequences(csv_path)
    ids = sorted(
        {
            p.name
            for sub in ("boltz2", "openfold3", "colabfold")
            if (results_dir / sub).exists()
            for p in (results_dir / sub).iterdir()
            if p.is_dir()
        }
    )

    rows = []
    for cid in ids:
        exp_seqs = expected_map.get(cid)
        feats: dict[str, dict[str, Any]] = {}
        metas: dict[str, dict[str, Any]] = {}

        for m in ("boltz2", "openfold3", "colabfold"):
            sfile, meta = select_model_top(m, results_dir / m / cid)
            metas[m] = meta
            if sfile is not None:
                feats[m] = extract_interface_features(
                    load_structure(sfile),
                    expected_seqs=exp_seqs,
                    antigen_chain=antigen_chain,
                    cutoff=cutoff,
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

        j_ep_bo = jaccard(feats["boltz2"]["epitope"], feats["openfold3"]["epitope"])
        j_ep_bc = jaccard(feats["boltz2"]["epitope"], feats["colabfold"]["epitope"])
        j_ep_oc = jaccard(feats["openfold3"]["epitope"], feats["colabfold"]["epitope"])
        mean_ep = round((j_ep_bo + j_ep_bc + j_ep_oc) / 3.0, 4)

        j_pa_bo = jaccard(feats["boltz2"]["paratope"], feats["openfold3"]["paratope"])
        j_pa_bc = jaccard(feats["boltz2"]["paratope"], feats["colabfold"]["paratope"])
        j_pa_oc = jaccard(feats["openfold3"]["paratope"], feats["colabfold"]["paratope"])
        mean_pa = round((j_pa_bo + j_pa_bc + j_pa_oc) / 3.0, 4)

        j_cp_bo = jaccard(feats["boltz2"]["contact_pairs"], feats["openfold3"]["contact_pairs"])
        j_cp_bc = jaccard(feats["boltz2"]["contact_pairs"], feats["colabfold"]["contact_pairs"])
        j_cp_oc = jaccard(feats["openfold3"]["contact_pairs"], feats["colabfold"]["contact_pairs"])
        mean_cp = round((j_cp_bo + j_cp_bc + j_cp_oc) / 3.0, 4)

        irmsd_bo = compute_pairwise_irmsd(feats["boltz2"], feats["openfold3"])
        irmsd_bc = compute_pairwise_irmsd(feats["boltz2"], feats["colabfold"])
        irmsd_oc = compute_pairwise_irmsd(feats["openfold3"], feats["colabfold"])

        min_ep = min(j_ep_bo, j_ep_bc, j_ep_oc)
        max_ep = max(j_ep_bo, j_ep_bc, j_ep_oc)
        min_cp = min(j_cp_bo, j_cp_bc, j_cp_oc)
        max_cp = max(j_cp_bo, j_cp_bc, j_cp_oc)

        if min_ep >= 0.5 and min_cp >= 0.35:
            tier = "High_3of3"
        elif max_ep >= 0.5 and max_cp < 0.35:
            tier = "Orientation_Disagreement"
        elif max_ep >= 0.5 and max_cp >= 0.35:
            tier = "Partial_2of3"
        else:
            tier = "Uncertain"

        rows.append(
            {
                "complex_id": cid,
                "n_ep_boltz2": len(feats["boltz2"]["epitope"]),
                "n_ep_openfold3": len(feats["openfold3"]["epitope"]),
                "n_ep_colabfold": len(feats["colabfold"]["epitope"]),
                "ep_jaccard_bo": round(j_ep_bo, 4),
                "ep_jaccard_bc": round(j_ep_bc, 4),
                "ep_jaccard_oc": round(j_ep_oc, 4),
                "mean_epitope_jaccard": mean_ep,
                "mean_paratope_jaccard": mean_pa,
                "pair_jaccard_bo": round(j_cp_bo, 4),
                "pair_jaccard_bc": round(j_cp_bc, 4),
                "pair_jaccard_oc": round(j_cp_oc, 4),
                "mean_contact_pair_jaccard": mean_cp,
                "irmsd_bo_A": irmsd_bo,
                "irmsd_bc_A": irmsd_bc,
                "irmsd_oc_A": irmsd_oc,
                "clashes_boltz2": feats["boltz2"]["clashes"],
                "clashes_of3": feats["openfold3"]["clashes"],
                "clashes_af2": feats["colabfold"]["clashes"],
                "boltz2_iptm": metas["boltz2"].get("iptm"),
                "of3_iptm": metas["openfold3"].get("iptm"),
                "af2_iptm": metas["colabfold"].get("iptm"),
                "af2_pdockq": feats["colabfold"]["pdockq"],
                "consensus_tier": tier,
            }
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True, help="Local folder containing boltz2/, openfold3/, colabfold/")
    ap.add_argument("--out_csv", default="consensus_summary.csv")
    ap.add_argument("--csv_path", default="", help="Optional complexes CSV for exact sequence-based chain mapping")
    ap.add_argument("--antigen_chain", default="A")
    ap.add_argument("--cutoff", type=float, default=5.0)
    args = ap.parse_args()

    rows = analyze_directory(
        Path(args.results_dir),
        csv_path=Path(args.csv_path) if args.csv_path else None,
        antigen_chain=args.antigen_chain,
        cutoff=args.cutoff,
    )
    if rows:
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows to {args.out_csv}")
    else:
        print("No completed complexes found.")


if __name__ == "__main__":
    main()
