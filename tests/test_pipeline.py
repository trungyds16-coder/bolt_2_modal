"""Unit tests for modal_pipeline.py, analyze_consensus.py, fetch_sabdab_viral_abag.py, and colab_a100_companion.py."""

import csv
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
from scripts import colab_a100_companion as cc  # noqa: E402
from scripts import fetch_sabdab_viral_abag as fs  # noqa: E402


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
    assert len(doc["sequences"]) == 6
    assert doc["sequences"][0]["protein"]["id"] == "A"
    assert doc["sequences"][0]["protein"]["msa"] == "/vol/msa/a.a3m"
    assert doc["sequences"][2]["protein"]["id"] == "L"
    assert doc["sequences"][3]["ligand"] == {"id": "G1", "ccd": "NAG"}
    assert len(doc["constraints"]) == 3


def test_build_boltz_yaml_vhh_omits_light_and_glycan():
    raw = mp.build_boltz_yaml(SAMPLE_VHH)
    doc = yaml.safe_load(raw)
    assert [s["protein"]["id"] for s in doc["sequences"]] == ["A", "H"]
    assert "constraints" not in doc


def test_build_openfold3_json_schema_ab_and_vhh():
    ab_doc = json.loads(mp.build_openfold3_json(SAMPLE_AB, main_msas={"A": ["/vol/msa/a.a3m"]}))
    q = ab_doc["queries"]["01_S309_RBD_WT"]
    assert set(q.keys()) == {"chains", "use_msas"}
    assert [c["chain_ids"][0] for c in q["chains"]] == ["A", "H", "L"]

    vhh_doc = json.loads(mp.build_openfold3_json(SAMPLE_VHH))
    assert [c["chain_ids"][0] for c in vhh_doc["queries"]["16_Nb_VHH_BA1"]["chains"]] == ["A", "H"]


def test_build_colabfold_and_chai1_fasta():
    assert mp.build_colabfold_fasta(SAMPLE_AB).endswith(
        f"{SAMPLE_AB['antigen_seq']}:{SAMPLE_AB['heavy_seq']}:{SAMPLE_AB['light_seq']}\n"
    )
    assert mp.build_colabfold_fasta(SAMPLE_VHH).endswith(
        f"{SAMPLE_VHH['antigen_seq']}:{SAMPLE_VHH['heavy_seq']}\n"
    )

    chai_ab = mp.build_chai1_fasta(SAMPLE_AB)
    assert ">protein|name=antigen\n" in chai_ab
    assert ">protein|name=heavy\n" in chai_ab
    assert ">protein|name=light\n" in chai_ab

    chai_vhh = mp.build_chai1_fasta(SAMPLE_VHH)
    assert ">protein|name=light" not in chai_vhh


def test_complexes_41_csv_valid():
    csv_path = ROOT / "data" / "complexes_41.csv"
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 41
    assert all(r["complex_id"] and r["antigen_seq"] and r["heavy_seq"] for r in rows)
    assert sum(1 for r in rows if r["glycan_n343"] == "true") == 2
    assert sum(1 for r in rows if not r["light_seq"].strip()) == 1


def test_parse_rcsb_fasta_separates_auth_and_label_ids():
    fasta = (
        ">8XYZ_1|Chains A, B[auth H]|Heavy chain\n"
        "EVQLVESGGGLVQ\n"
        ">8XYZ_2|Chain H[auth A]|Viral antigen\n"
        "TNLCPFGEVFNAT\n"
    )
    auth_seqs, label_seqs = fs.parse_rcsb_fasta(fasta)
    # auth chain H must NOT be overwritten by label chain H of the antigen!
    assert auth_seqs["H"] == "EVQLVESGGGLVQ"
    assert auth_seqs["A"] == "TNLCPFGEVFNAT"
    assert label_seqs["H"] == "TNLCPFGEVFNAT"


def test_virus_classification_and_redundancy_filter():
    assert fs.classify_virus_family("Spike glycoprotein", "SARS-CoV-2") == "SARS-CoV-2_Coronaviridae"
    assert fs.classify_virus_family("Hemagglutinin HA1", "Influenza A virus") == "Orthomyxoviridae_Influenza"
    assert fs.classify_virus_family("Lysozyme", "Gallus gallus") is None

    accepted = [{"antigen_seq": "A" * 100, "heavy_seq": "E" * 100}]
    assert fs.is_redundant("A" * 100, "E" * 100, accepted)
    assert not fs.is_redundant("M" * 100, "Q" * 100, accepted)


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


def test_analyze_consensus_4models_top_rank_flip_clash_and_stats(tmp_path: Path):
    cid = "TEST_AB_01"
    ag = [(float(i * 5), 0.0, 0.0) for i in range(6)]
    h_pose1 = [(0.0, 4.0, 0.0), (5.0, 4.0, 0.0), (10.0, 4.0, 0.0)]
    l_pose1 = [(15.0, 4.0, 0.0), (20.0, 4.0, 0.0)]

    # Boltz-2: model_1 has higher confidence than model_0
    b_dir = tmp_path / "boltz2" / cid
    _write_synthetic_pdb(b_dir / f"{cid}_model_0.pdb", ("A", "H", "L"), ag, [(99.0, 99.0, 99.0)] * 3, l_pose1)
    (b_dir / f"confidence_{cid}_model_0.json").write_text(
        json.dumps({"confidence_score": 0.25, "iptm": 0.2}), encoding="utf-8"
    )
    _write_synthetic_pdb(b_dir / f"{cid}_model_1.pdb", ("A", "H", "L"), ag, h_pose1, l_pose1)
    (b_dir / f"confidence_{cid}_model_1.json").write_text(
        json.dumps({"confidence_score": 0.91, "iptm": 0.88}), encoding="utf-8"
    )

    # OpenFold3: steric clash (<2.0 A) on res 1
    o_dir = tmp_path / "openfold3" / cid
    h_clash = [(0.0, 1.5, 0.0), (5.0, 4.0, 0.0), (10.0, 4.0, 0.0)]
    _write_synthetic_pdb(o_dir / f"{cid}_seed1_sample1_model.pdb", ("A", "H", "L"), ag, h_clash, l_pose1)
    (o_dir / f"{cid}_seed1_sample1_confidences_aggregated.json").write_text(
        json.dumps({"sample_ranking_score": 0.85, "iptm": 0.83}), encoding="utf-8"
    )

    # ColabFold: A/B/C remapping + 180-deg flip
    c_dir = tmp_path / "colabfold" / cid
    h_flipped = [(10.0, 4.0, 0.0), (5.0, 4.0, 0.0), (0.0, 4.0, 0.0)]
    _write_synthetic_pdb(
        c_dir / f"{cid}_relaxed_rank_001_model_1.pdb", ("A", "B", "C"), ag, h_flipped, l_pose1, bfactor=92.0
    )
    (c_dir / f"{cid}_scores_rank_001_model_1.json").write_text(
        json.dumps({"iptm": 0.86, "ptm": 0.90, "plddt": [90.0, 92.0]}), encoding="utf-8"
    )

    # Chai-1: model_idx_1 higher aggregate_score than model_idx_0
    ch_dir = tmp_path / "chai1" / cid
    _write_synthetic_pdb(ch_dir / "pred.model_idx_0.pdb", ("A", "H", "L"), ag, [(99.0, 99.0, 99.0)] * 3, l_pose1)
    np.savez(ch_dir / "scores.model_idx_0.npz", aggregate_score=np.array([0.30]), iptm=np.array([0.25]))
    _write_synthetic_pdb(ch_dir / "pred.model_idx_1.pdb", ("A", "H", "L"), ag, h_pose1, l_pose1)
    np.savez(ch_dir / "scores.model_idx_1.npz", aggregate_score=np.array([0.89]), iptm=np.array([0.87]))

    rows = ac.analyze_directory(tmp_path)
    assert len(rows) == 1
    r = rows[0]

    assert r["n_models"] == 4
    assert r["ep_j_boltz2_openfold3"] == 1.0
    assert r["pair_j_boltz2_openfold3"] == 1.0
    assert r["ep_j_boltz2_chai1"] == 1.0
    assert r["pair_j_boltz2_chai1"] == 1.0
    assert r["ep_j_boltz2_colabfold"] == 1.0
    assert r["pair_j_boltz2_colabfold"] < 1.0
    assert r["clashes_boltz2"] == 0
    assert r["clashes_openfold3"] == 1
    assert r["chai1_iptm"] == 0.87
    assert r["af2_pdockq"] is not None

    # Q1 stats utilities
    assert ac.compute_roc_auc([0, 0, 1, 1], [0.1, 0.3, 0.7, 0.9]) == 1.0
    assert ac.holm_bonferroni([0.01, 0.04, 0.20]) == [0.03, 0.08, 0.20]


def test_colab_companion_atomic_checkpoint(tmp_path: Path):
    local_dir = tmp_path / "local"
    drive_dir = tmp_path / "drive"
    local_dir.mkdir()

    # Empty dir must fail validation
    with pytest.raises(RuntimeError):
        cc.validate_struct_outputs(local_dir)

    big_pdb = local_dir / "test_relaxed_rank_001.pdb"
    big_pdb.write_text("ATOM " * 300, encoding="utf-8")
    valid = cc.validate_struct_outputs(local_dir)
    cc.copy_results_atomic(local_dir, drive_dir, "TEST_01", valid)
    assert (drive_dir / "test_relaxed_rank_001.pdb").exists()
    flag = json.loads((drive_dir / "done.flag").read_text(encoding="utf-8"))
    assert flag["complex_id"] == "TEST_01"
    assert flag["n_struct_files"] == 1
