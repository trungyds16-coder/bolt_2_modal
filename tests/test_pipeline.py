"""Unit tests for modal_pipeline.py input builders and scripts/analyze_consensus.py."""

import csv
import json
import sys
import types
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Provide a lightweight modal stub only when modal is not installed in local test env
if "modal" not in sys.modules:
    try:
        import modal  # noqa: F401
    except ImportError:
        stub = types.ModuleType("modal")

        class _DummyApp:
            def __init__(self, *a, **kw):
                pass

            def function(self, *a, **kw):
                return lambda fn: fn

            def local_entrypoint(self, *a, **kw):
                return lambda fn: fn

        class _DummyImage:
            @classmethod
            def debian_slim(cls, *a, **kw):
                return cls()

            def apt_install(self, *a, **kw):
                return self

            def pip_install(self, *a, **kw):
                return self

        class _DummyNS:
            @staticmethod
            def from_name(*a, **kw):
                return object()

        stub.App = _DummyApp
        stub.Image = _DummyImage
        stub.Volume = _DummyNS
        stub.Secret = _DummyNS
        sys.modules["modal"] = stub

import modal_pipeline as mp  # noqa: E402
from scripts import analyze_consensus as ac  # noqa: E402


SAMPLE_AB = {
    "complex_id": "01_S309_RBD_WT",
    "glycan_n343": "true",
    "antigen_seq": "TNLCPFGEVFNATRFASVYA",
    "heavy_seq": "EVQLVESGGGLVQPGGSLRL",
    "light_seq": "DIQMTQSPSSLSASVGDRVT",
}

SAMPLE_VHH = {
    "complex_id": "16_Nb_VHH_BA1",
    "glycan_n343": "false",
    "antigen_seq": "TNLCPFGEVFNATRFASVYA",
    "heavy_seq": "QVQLVESGGGLVQAGGSLRL",
    "light_seq": "",
}


def test_build_boltz_yaml_ab_with_glycan_and_msa():
    raw = mp.build_boltz_yaml(SAMPLE_AB, msa_paths={"A": "/vol/msa/a.a3m"})
    doc = yaml.safe_load(raw)
    assert doc["version"] == 1
    assert len(doc["sequences"]) == 6  # A, H, L + G1, G2, G3
    assert doc["sequences"][0]["protein"]["id"] == "A"
    assert doc["sequences"][0]["protein"]["msa"] == "/vol/msa/a.a3m"
    assert doc["sequences"][2]["protein"]["id"] == "L"
    assert doc["sequences"][3]["ligand"] == {"id": "G1", "ccd": "NAG"}
    assert len(doc["constraints"]) == 3
    assert doc["constraints"][0]["bond"]["atom1"] == ["A", 11, "ND2"]


def test_build_boltz_yaml_vhh_omits_light_and_glycan():
    raw = mp.build_boltz_yaml(SAMPLE_VHH)
    doc = yaml.safe_load(raw)
    assert len(doc["sequences"]) == 2
    ids = [s["protein"]["id"] for s in doc["sequences"]]
    assert ids == ["A", "H"]
    assert "constraints" not in doc


def test_build_openfold3_json_schema_ab_and_vhh():
    ab_doc = json.loads(
        mp.build_openfold3_json(SAMPLE_AB, main_msas={"A": ["/vol/msa/a.a3m"]})
    )
    q = ab_doc["queries"]["01_S309_RBD_WT"]
    assert set(q.keys()) == {"chains", "use_msas"}
    assert [c["chain_ids"][0] for c in q["chains"]] == ["A", "H", "L"]
    assert q["chains"][0]["main_msa_file_paths"] == ["/vol/msa/a.a3m"]
    for c in q["chains"]:
        assert set(c.keys()) <= {
            "molecule_type",
            "chain_ids",
            "sequence",
            "main_msa_file_paths",
            "paired_msa_file_paths",
        }

    vhh_doc = json.loads(mp.build_openfold3_json(SAMPLE_VHH))
    vhh_chains = vhh_doc["queries"]["16_Nb_VHH_BA1"]["chains"]
    assert [c["chain_ids"][0] for c in vhh_chains] == ["A", "H"]


def test_build_colabfold_fasta():
    ab_fa = mp.build_colabfold_fasta(SAMPLE_AB)
    assert ab_fa == f">01_S309_RBD_WT\n{SAMPLE_AB['antigen_seq']}:{SAMPLE_AB['heavy_seq']}:{SAMPLE_AB['light_seq']}\n"

    vhh_fa = mp.build_colabfold_fasta(SAMPLE_VHH)
    assert vhh_fa == f">16_Nb_VHH_BA1\n{SAMPLE_VHH['antigen_seq']}:{SAMPLE_VHH['heavy_seq']}\n"


def test_complexes_41_csv_valid():
    csv_path = ROOT / "data" / "complexes_41.csv"
    assert csv_path.exists()
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 41
    assert all(r["complex_id"] and r["antigen_seq"] and r["heavy_seq"] for r in rows)
    assert sum(1 for r in rows if r["glycan_n343"] == "true") == 2
    assert sum(1 for r in rows if not r["light_seq"].strip()) == 1


def _write_synthetic_pdb(
    path: Path,
    chain_ids: tuple[str, str, str],
    ag_coords: list[tuple[float, float, float]],
    ab_h_coords: list[tuple[float, float, float]],
    ab_l_coords: list[tuple[float, float, float]],
    bfactor: float = 90.0,
) -> None:
    lines = []
    atom_serial = 1
    res_map = [
        (chain_ids[0], ag_coords, "ALA"),
        (chain_ids[1], ab_h_coords, "GLY"),
        (chain_ids[2], ab_l_coords, "SER"),
    ]
    for cid, coords, resn in res_map:
        for idx, (x, y, z) in enumerate(coords, start=1):
            lines.append(
                f"ATOM  {atom_serial:5d}  CA  {resn} {cid}{idx:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{bfactor:6.2f}           C"
            )
            atom_serial += 1
    lines.append("END")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_analyze_consensus_top_rank_chain_norm_flip_and_clash(tmp_path: Path):
    cid = "TEST_AB_01"
    ag = [(float(i * 5), 0.0, 0.0) for i in range(6)]
    h_pose1 = [(0.0, 4.0, 0.0), (5.0, 4.0, 0.0), (10.0, 4.0, 0.0)]
    l_pose1 = [(15.0, 4.0, 0.0), (20.0, 4.0, 0.0)]

    # Boltz-2: model_0 low confidence, model_1 high confidence (should select model_1)
    b_dir = tmp_path / "boltz2" / cid
    _write_synthetic_pdb(b_dir / f"{cid}_model_0.pdb", ("A", "H", "L"), ag, [(99.0, 99.0, 99.0)] * 3, l_pose1)
    (b_dir / f"confidence_{cid}_model_0.json").write_text(
        json.dumps({"confidence_score": 0.25, "iptm": 0.2}), encoding="utf-8"
    )
    _write_synthetic_pdb(b_dir / f"{cid}_model_1.pdb", ("A", "H", "L"), ag, h_pose1, l_pose1)
    (b_dir / f"confidence_{cid}_model_1.json").write_text(
        json.dumps({"confidence_score": 0.91, "iptm": 0.88}), encoding="utf-8"
    )

    # OpenFold3: sample_2 higher ranking score, and has a steric clash (<2.0 A) on res 1
    o_dir = tmp_path / "openfold3" / cid
    h_clash = [(0.0, 1.5, 0.0), (5.0, 4.0, 0.0), (10.0, 4.0, 0.0)]
    _write_synthetic_pdb(o_dir / f"{cid}_seed1_sample1_model.pdb", ("A", "H", "L"), ag, h_clash, l_pose1)
    (o_dir / f"{cid}_seed1_sample1_confidences_aggregated.json").write_text(
        json.dumps({"sample_ranking_score": 0.85, "iptm": 0.83}), encoding="utf-8"
    )

    # ColabFold: outputs chains A, B, C instead of A, H, L AND flips H orientation onto same epitope
    c_dir = tmp_path / "colabfold" / cid
    h_flipped = [(10.0, 4.0, 0.0), (5.0, 4.0, 0.0), (0.0, 4.0, 0.0)]  # swaps H1 and H3 -> 180-deg flip!
    _write_synthetic_pdb(
        c_dir / f"{cid}_relaxed_rank_001_model_1.pdb", ("A", "B", "C"), ag, h_flipped, l_pose1, bfactor=92.0
    )
    (c_dir / f"{cid}_scores_rank_001_model_1.json").write_text(
        json.dumps({"iptm": 0.86, "ptm": 0.90, "plddt": [90.0, 92.0]}), encoding="utf-8"
    )

    rows = ac.analyze_directory(tmp_path)
    assert len(rows) == 1
    r = rows[0]

    # Boltz2 vs OpenFold3 share identical epitope & contact pairs (high agreement)
    assert r["ep_jaccard_bo"] == 1.0
    assert r["pair_jaccard_bo"] == 1.0
    # ColabFold shares the exact same epitope (<5 A) via A/B/C -> A/H/L mapping
    assert r["ep_jaccard_bc"] == 1.0
    # ...but contact-pair Jaccard catches the H1<->H3 180-degree flip!
    assert r["pair_jaccard_bc"] < 1.0
    # Steric clash count detected on OpenFold3 (1.5 A < 2.0 A)
    assert r["clashes_boltz2"] == 0
    assert r["clashes_of3"] == 1
    # Top-rank confidence metadata parsed accurately
    assert r["boltz2_iptm"] == 0.88
    assert r["of3_iptm"] == 0.83
    assert r["af2_iptm"] == 0.86
    assert r["af2_pdockq"] is not None
    assert r["irmsd_bo_A"] is not None and r["irmsd_bo_A"] >= 0.0
