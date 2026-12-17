"""Unit tests for v2.2 pipeline (modal_pipeline, fetch_sabdab_viral_abag, analyze_consensus, colab_a100_companion)."""

import csv
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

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
from scripts import lightning_gpu_companion as lg  # noqa: E402
from scripts import run_boltz2_nim_csv as nim  # noqa: E402


SAMPLE_AB = {
    "complex_id": "04_S309_RBD_WT_N343Glycan",
    "glycan_n343": "true",
    "antigen_seq": "TNLCPFGEVFNATRFASVYA",
    "heavy_seq": "EVQLVESGGGLVQPGGSLRL",
    "light_seq": "DIQMTQSPSSLSASVGDRVT",
}

SAMPLE_VHH = {
    "complex_id": "17_Hollingsworth_7A9_RBD_BA1",
    "glycan_n343": "false",
    "antigen_seq": "TNLCPFGEVFNATRFASVYA",
    "heavy_seq": "QVQLVESGGGLVQAGGSLRL",
    "light_seq": "",
}


def test_build_boltz_yaml_ab_with_glycan_and_asn_guard():
    raw = mp.build_boltz_yaml(SAMPLE_AB, msa_paths={"A": "/vol/msa/boltz2/abc.csv"})
    doc = yaml.safe_load(raw)
    assert doc["version"] == 1
    assert len(doc["sequences"]) == 6
    assert doc["sequences"][0]["protein"]["id"] == "A"
    assert doc["sequences"][0]["protein"]["msa"] == "/vol/msa/boltz2/abc.csv"
    assert doc["sequences"][2]["protein"]["id"] == "L"
    assert doc["sequences"][3]["ligand"] == {"id": "G1", "ccd": "NAG"}
    assert len(doc["constraints"]) == 3

    bad_row = {**SAMPLE_AB, "glycan_site_idx": "1"}  # idx 1 is 'T', not 'N'
    with pytest.raises(ValueError, match="requires Asn"):
        mp.build_boltz_yaml(bad_row)


def test_build_boltz_yaml_vhh_omits_light_and_glycan():
    raw = mp.build_boltz_yaml(SAMPLE_VHH)
    doc = yaml.safe_load(raw)
    assert [s["protein"]["id"] for s in doc["sequences"]] == ["A", "H"]
    assert "constraints" not in doc


def test_msa_converters_boltz_csv_and_colabfold_multimer_a3m():
    a3m = ">101\nACDEF\n>hit1\nACaaDEF\n>hit1_dup\nACDEF\n>hit2\nACDYF\n"
    csv_txt = mp.a3m_to_boltz_csv(a3m, "ACDEF")
    lines = csv_txt.strip().splitlines()
    assert lines[0] == "key,sequence"
    assert lines[1] == "0,ACDEF"
    assert lines[2] == "-1,ACDYF"
    assert len(lines) == 3

    multi = mp.assemble_colabfold_multimer_a3m(
        ["ACDEF", "GHIK"],
        [">101\nACDEF\n>h1\nACDYF\n", ">101\nGHIK\n>h2\nGHVK\n"],
    )
    mlines = multi.splitlines()
    assert mlines[0] == "#5,4\t1,1"
    assert mlines[1] == ">101\t102"
    assert mlines[2] == "ACDEFGHIK"
    assert "ACDYF----" in multi
    assert "-----GHVK" in multi


def test_build_openfold3_json_and_chai1_fasta():
    ab_doc = json.loads(mp.build_openfold3_json(SAMPLE_AB, main_msas={"A": ["/vol/msa/chains/a.a3m"]}))
    q = ab_doc["queries"]["04_S309_RBD_WT_N343Glycan"]
    assert set(q.keys()) == {"chains", "use_msas"}
    assert [c["chain_ids"][0] for c in q["chains"]] == ["A", "H", "L"]

    vhh_doc = json.loads(mp.build_openfold3_json(SAMPLE_VHH))
    assert [c["chain_ids"][0] for c in vhh_doc["queries"]["17_Hollingsworth_7A9_RBD_BA1"]["chains"]] == ["A", "H"]

    chai_ab = mp.build_chai1_fasta(SAMPLE_AB)
    assert ">protein|name=antigen\n" in chai_ab
    assert ">protein|name=heavy\n" in chai_ab
    assert ">protein|name=light\n" in chai_ab
    assert ">protein|name=light" not in mp.build_chai1_fasta(SAMPLE_VHH)


def test_validate_model_outputs_requires_confidence_and_remote_exists_errors(tmp_path: Path):
    b_dir = tmp_path / "boltz2"
    b_dir.mkdir()
    (b_dir / "x_model_0.cif").write_text("ATOM " * 300, encoding="utf-8")
    with pytest.raises(RuntimeError, match="confidence"):
        mp.validate_model_outputs(str(b_dir), model_name="boltz2")
    (b_dir / "confidence_x_model_0.json").write_text('{"confidence_score": 0.9}', encoding="utf-8")
    assert len(mp.validate_model_outputs(str(b_dir), model_name="boltz2")) == 1

    with patch.dict("os.environ", {"RCLONE_CONF_TEXT": "[gdrive]\n", "RCLONE_REMOTE": "gdrive:test"}):
        with patch("modal_pipeline.subprocess.run") as mock_run, patch("modal_pipeline.time.sleep"):
            mock_run.return_value = types.SimpleNamespace(returncode=3, stdout="", stderr="directory not found")
            assert mp.remote_exists("boltz2/x/done.flag") is False

            mock_run.return_value = types.SimpleNamespace(returncode=1, stdout="", stderr="HTTP 429 rate limit")
            with pytest.raises(RuntimeError, match="rclone lsf failed"):
                mp.remote_exists("boltz2/x/done.flag", retries=2)


def test_complexes_41_csv_valid():
    csv_path = ROOT / "data" / "complexes_41.csv"
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 41
    assert all(r["complex_id"] and r["antigen_seq"] and r["heavy_seq"] for r in rows)
    assert sum(1 for r in rows if r["glycan_n343"] == "true") == 2
    assert sum(1 for r in rows if not r["light_seq"].strip()) == 1


def test_fetch_sabdab_zero_leakage_classification_local_dedup_and_cdrh3():
    fasta = (
        ">8XYZ_1|Chains A, B[auth H]|Heavy chain\n"
        "EVQLVESGGGLVQ\n"
        ">8XYZ_2|Chain H[auth A]|Viral antigen\n"
        "TNLCPFGEVFNAT\n"
    )
    auth_seqs, label_seqs = fs.parse_rcsb_fasta(fasta)
    assert auth_seqs["H"] == "EVQLVESGGGLVQ"
    assert auth_seqs["A"] == "TNLCPFGEVFNAT"
    assert label_seqs["H"] == "TNLCPFGEVFNAT"

    assert fs.classify_virus_family("Spike glycoprotein", "SARS-CoV-2") == "SARS-CoV-2_Coronaviridae"
    assert fs.classify_virus_family("Hemagglutinin HA1", "Influenza A virus") == "Orthomyxoviridae_Influenza"
    assert fs.classify_virus_family("Rotavirus VP7", "Rotavirus A") == "Sedoreoviridae_Rotavirus"
    assert fs.classify_virus_family("Adenovirus hexon", "Human adenovirus") == "Adenoviridae_Adenovirus"
    assert fs.classify_virus_family("Myelin oligodendrocyte glycoprotein", "Homo sapiens") is None
    assert fs.classify_virus_family("Lysozyme", "Gallus gallus") is None

    # RBD (200 aa) inside Spike (600 aa) with same VH must be caught by local_seq_identity!
    rbd = "MKTIIALSYIFCLVFA" * 12
    spike = ("G" * 200) + rbd + ("P" * 200)
    vh = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDYTRGAWFGESLIGGFDNWGQGTLVTVSS"
    vh_other = "QVQLQQSGAEVKKPGSSVKVSCKASGGTFSSYAISWVRQAPGQGLEWMGGIIPIFGTANYAQKFQGRVTITADESTSTAYMELSSLRSEDTAVYYCARHLVGYGMDVWGQGTTVTVSS"

    accepted = [{"antigen_seq": spike, "heavy_seq": vh}]
    assert fs.local_seq_identity(rbd, spike) == 1.0
    assert fs.is_redundant(rbd, vh, accepted)
    # Distinct antibody on same antigen must NOT be discarded!
    assert not fs.is_redundant(rbd, vh_other, accepted)

    h3_len, h3_bin = fs.estimate_cdr_h3(vh)
    assert h3_len == 18
    assert h3_bin == "long_ge17"


def _write_synthetic_pdb(
    path: Path,
    chain_ids: tuple[str, str, str],
    ag_coords: list[tuple[float, float, float]],
    ab_h_coords: list[tuple[float, float, float]],
    ab_l_coords: list[tuple[float, float, float]],
    bfactor: float = 90.0,
    with_glycan: bool = False,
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
    if with_glycan:
        lines.append(
            f"HETATM{atom_serial:5d}  C1  NAG G   1    "
            f"{ab_h_coords[0][0]:8.3f}{ab_h_coords[0][1] - 2.5:8.3f}{ab_h_coords[0][2]:8.3f}  1.00 80.00           C"
        )
    lines.append("END")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_analyze_consensus_v22_metrics_glycan_majority_and_q1_stats(tmp_path: Path):
    cid = "TEST_AB_01"
    ag = [(float(i * 5), 0.0, 0.0) for i in range(6)]
    h_pose1 = [(0.0, 4.0, 0.0), (5.0, 4.0, 0.0), (10.0, 4.0, 0.0)]
    l_pose1 = [(15.0, 4.0, 0.0), (20.0, 4.0, 0.0)]

    # Boltz-2: null confidence_score on model_0 must not crash; model_1 wins + has glycan contact
    b_dir = tmp_path / "boltz2" / cid
    _write_synthetic_pdb(b_dir / f"{cid}_model_0.pdb", ("A", "H", "L"), ag, [(99.0, 99.0, 99.0)] * 3, l_pose1)
    (b_dir / f"confidence_{cid}_model_0.json").write_text(
        json.dumps({"confidence_score": None, "iptm": 0.2}), encoding="utf-8"
    )
    _write_synthetic_pdb(b_dir / f"{cid}_model_1.pdb", ("A", "H", "L"), ag, h_pose1, l_pose1, with_glycan=True)
    (b_dir / f"confidence_{cid}_model_1.json").write_text(
        json.dumps({"confidence_score": 0.91, "iptm": 0.88}), encoding="utf-8"
    )

    # OpenFold3: steric clash (<2.0 A) on res 1, still same epitope/pairs
    o_dir = tmp_path / "openfold3" / cid
    h_clash = [(0.0, 1.5, 0.0), (5.0, 4.0, 0.0), (10.0, 4.0, 0.0)]
    _write_synthetic_pdb(o_dir / f"{cid}_seed1_sample1_model.pdb", ("A", "H", "L"), ag, h_clash, l_pose1)
    (o_dir / f"{cid}_seed1_sample1_confidences_aggregated.json").write_text(
        json.dumps({"sample_ranking_score": 0.85, "iptm": 0.83}), encoding="utf-8"
    )

    # ColabFold: A/B/C remapping + 180-deg flip across H & L (disagrees on contact pairs with the other 3!)
    c_dir = tmp_path / "colabfold" / cid
    h_flipped = [(10.0, 4.0, 0.0), (5.0, 4.0, 0.0), (0.0, 4.0, 0.0)]
    l_flipped = [(20.0, 4.0, 0.0), (15.0, 4.0, 0.0)]
    _write_synthetic_pdb(
        c_dir / f"{cid}_relaxed_rank_001_model_1.pdb", ("A", "B", "C"), ag, h_flipped, l_flipped, bfactor=92.0
    )
    (c_dir / f"{cid}_scores_rank_001_model_1.json").write_text(
        json.dumps({"iptm": 0.86, "ptm": 0.90, "plddt": [90.0, 92.0]}), encoding="utf-8"
    )

    # Chai-1: model_idx_1 matches Boltz-2 and OpenFold3 -> forms Majority_3of4 clique!
    ch_dir = tmp_path / "chai1" / cid
    _write_synthetic_pdb(ch_dir / "pred.model_idx_0.pdb", ("A", "H", "L"), ag, [(99.0, 99.0, 99.0)] * 3, l_pose1)
    np.savez(ch_dir / "scores.model_idx_0.npz", aggregate_score=np.array([0.30]), iptm=np.array([0.25]))
    _write_synthetic_pdb(ch_dir / "pred.model_idx_1.pdb", ("A", "H", "L"), ag, h_pose1, l_pose1)
    np.savez(ch_dir / "scores.model_idx_1.npz", aggregate_score=np.array([0.89]), iptm=np.array([0.87]))

    rows = ac.analyze_directory(tmp_path)
    assert len(rows) == 1
    r = rows[0]

    assert r["n_models"] == 4
    assert r["consensus_tier"] == "Majority_3of4"
    assert r["glycan_contacts_boltz2"] == 1
    assert r["ep_j_boltz2_openfold3"] == 1.0
    assert r["pair_j_boltz2_openfold3"] == 1.0
    assert r["ep_j_boltz2_chai1"] == 1.0
    assert r["pair_j_boltz2_colabfold"] < 1.0
    assert r["clashes_boltz2"] == 0
    assert r["clashes_openfold3"] == 1
    assert r["irmsd_boltz2_chai1_A"] == 0.0
    assert r["paratope_rmsd_boltz2_chai1_A"] == 0.0
    assert r["af2_pdockq"] is not None

    # Merged Fab H+L PDB writer
    feats = ac.extract_interface_features(ac.load_structure(b_dir / f"{cid}_model_1.pdb"))
    merged_pdb = tmp_path / "merged.pdb"
    ac._write_merged_ab_ag_pdb(feats["chains"], merged_pdb)
    m_txt = merged_pdb.read_text(encoding="utf-8")
    assert " A   1 " in m_txt
    assert " B   1 " in m_txt
    assert " B1001 " in m_txt

    # Q1 stats utilities
    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    sa = [0.1, 0.2, 0.25, 0.3, 0.7, 0.8, 0.9, 0.95]
    sb = [0.2, 0.65, 0.35, 0.7, 0.6, 0.45, 0.75, 0.85]
    assert ac.compute_roc_auc(labels, sa) == 1.0
    assert ac.compute_pr_auc(labels, sa) == 1.0
    dl = ac.delong_roc_test(labels, sa, sb)
    assert dl["auc_a"] == 1.0 and dl["delta_auc"] > 0
    boot = ac.paired_bootstrap_delta_auc(labels, sa, sb, n_boot=200)
    assert boot["delta_auc"] > 0
    wx = ac.wilcoxon_signed_rank([0.5, 0.6, 0.7, 0.8, 0.9, 0.75], [0.2, 0.3, 0.3, 0.4, 0.4, 0.35])
    assert wx["p_raw"] < 0.05
    assert ac.holm_bonferroni([0.01, 0.04, 0.20]) == [0.03, 0.08, 0.20]

    # Summarize Q1 stats with synthetic DockQ & stratification
    synth_rows = [
        {
            "complex_id": f"C{i}",
            "virus_family": "SARS-CoV-2_Coronaviridae" if i < 3 else "Orthomyxoviridae_Influenza",
            "ab_type": "Ab",
            "method": "X-RAY",
            "cdr_h3_bin": "medium_12_16",
            "n_models": 4,
            "mean_epitope_jaccard": 0.1 * i,
            "mean_contact_pair_jaccard": 0.1 * i,
            "boltz2_iptm": 0.15 * i,
            "colabfold_iptm": 0.1 * i,
            "boltz2_dockq": 0.1 * i + 0.05,
            "colabfold_dockq": 0.08 * i,
        }
        for i in range(1, 7)
    ]
    q1 = ac.summarize_q1_stats(synth_rows)
    assert "boltz2" in q1["models"]
    assert q1["pairwise_wilcoxon_dockq"]
    assert "virus_family" in q1["stratified"]


def test_colab_companion_msa_validation_and_audit(tmp_path: Path):
    local_dir = tmp_path / "local"
    drive_root = tmp_path / "drive_root"
    drive_cf = drive_root / "colabfold"
    msa_dir = drive_root / "msa_cache" / "colabfold"
    local_dir.mkdir()
    (msa_dir / "TEST_01").mkdir(parents=True)
    (msa_dir / "TEST_01" / "TEST_01.a3m").write_text("#10\t1\n>101\nACDEFGHIKL\n", encoding="utf-8")

    assert cc.resolve_cached_msa(msa_dir, "TEST_01") == msa_dir / "TEST_01" / "TEST_01.a3m"

    with pytest.raises(RuntimeError):
        cc.validate_struct_outputs(local_dir, require_relaxed=True, require_scores=True)

    (local_dir / "TEST_01_relaxed_rank_001_model_1.pdb").write_text("ATOM " * 300, encoding="utf-8")
    with pytest.raises(RuntimeError, match="scores_rank_001"):
        cc.validate_struct_outputs(local_dir, require_relaxed=True, require_scores=True)

    (local_dir / "TEST_01_scores_rank_001_model_1.json").write_text('{"iptm": 0.8}', encoding="utf-8")
    valid = cc.validate_struct_outputs(local_dir, require_relaxed=True, require_scores=True)
    cc.copy_results_atomic(local_dir, drive_cf / "TEST_01", "TEST_01", valid)
    flag = json.loads((drive_cf / "TEST_01" / "done.flag").read_text(encoding="utf-8"))
    assert flag["complex_id"] == "TEST_01"

    # Audit CSV vs Drive root: TEST_01 complete on colabfold, broken on boltz2
    csv_path = tmp_path / "mini.csv"
    csv_path.write_text("complex_id,antigen_seq,heavy_seq\nTEST_01,AAA,EEE\nTEST_02,AAA,EEE\n", encoding="utf-8")
    (drive_root / "boltz2" / "TEST_01").mkdir(parents=True)
    (drive_root / "boltz2" / "TEST_01" / "done.flag").write_text("{}", encoding="utf-8")

    audit = cc.audit_drive_checkpoints(csv_path, drive_root)
    assert audit["models"]["colabfold"]["complete"] == 1
    assert audit["models"]["colabfold"]["next_start_idx"] == 1
    assert audit["models"]["boltz2"]["broken_done_flags"] == ["TEST_01"]


def test_nim_boltz2_csv_payload_msa_and_outputs(tmp_path: Path):
    import base64

    # Base64 rclone conf decoding
    raw_ini = "[trungyds]\ntype = drive\ntoken = {}\n"
    b64_ini = base64.b64encode(raw_ini.encode("utf-8")).decode("ascii")
    txt, sec = nim.decode_rclone_conf(b64_ini)
    assert sec == "trungyds"
    assert "[trungyds]" in txt

    # MSA normalization drops redundant 'colabfold' key
    msa_norm = nim._extract_msa_dict(
        {
            "alignments": {
                "Uniref30_2302": {"A3M": {"alignment": ">101\nACDEF\n", "rank": 0}},
                "colabfold": {"a3m": ">101\nACDEF\n"},
            }
        }
    )
    assert "Uniref30_2302" in msa_norm and "colabfold" not in msa_norm

    # Payload for Fab + N343 glycan vs VHH (no light chain)
    fab_p = nim.build_nim_payload(SAMPLE_AB, msa_map={SAMPLE_AB["antigen_seq"]: msa_norm})
    assert len(fab_p["polymers"]) == 3
    assert "msa" in fab_p["polymers"][0]
    assert len(fab_p["ligands"]) == 3 and len(fab_p["constraints"]) == 3

    vhh_p = nim.build_nim_payload(SAMPLE_VHH)
    assert [p["id"] for p in vhh_p["polymers"]] == ["A", "H"]
    assert "ligands" not in vhh_p

    with pytest.raises(ValueError, match="requires Asn"):
        nim.build_nim_payload({**SAMPLE_AB, "glycan_site_idx": "1"})

    # NIM outputs must be readable by analyze_consensus.select_boltz2_top
    cid = SAMPLE_AB["complex_id"]
    out_dir = tmp_path / "nim_out"
    fake_cif = ("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n" * 20)
    nim_res = {
        "structures": [{"structure": fake_cif}, {"structure": fake_cif}],
        "confidence_scores": [0.42, 0.89],
        "iptm_scores": [0.35, 0.85],
        "ptm_scores": [0.55, 0.90],
        "complex_plddt_scores": [0.75, 0.91],
    }
    cifs = nim.save_nim_outputs(out_dir, cid, nim_res, elapsed_sec=12.5)
    assert len(cifs) == 2
    top_struct, top_meta = ac.select_boltz2_top(out_dir)
    assert top_struct is not None and top_struct.name == f"{cid}_model_1.cif"
    assert top_meta["iptm"] == 0.85


def test_lightning_gpu_companion_safety_and_commands(tmp_path: Path):
    lg.check_openfold3_version_cutoff("0.4.2")
    with pytest.raises(RuntimeError, match="OpenBind-0"):
        lg.check_openfold3_version_cutoff("0.5.0")

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    msa_dir = tmp_path / "msa_chai1"
    in_dir.mkdir()
    out_dir.mkdir()
    msa_dir.mkdir()
    fasta_ok = in_dir / "c1.fasta"
    fasta_bad = out_dir / "c1.fasta"

    with pytest.raises(ValueError, match="outside out_dir"):
        lg.build_chai1_cmd(fasta_bad, out_dir, msa_dir=msa_dir, msa_mode="cpu_cached")

    cmd_chai = lg.build_chai1_cmd(fasta_ok, out_dir, msa_dir=msa_dir, msa_mode="cpu_cached")
    assert "--msa-directory" in cmd_chai and "--use-msa-server" not in cmd_chai

    cmd_of3 = lg.build_openfold3_cmd(in_dir / "q.json", out_dir, diffusion_samples=5, msa_mode="cpu_cached")
    assert "--use_msa_server" in cmd_of3 and "false" in cmd_of3
    assert "--use_templates" in cmd_of3 and "false" in cmd_of3

    # Lightning AI pre-flight gate rejects missing local Chai-1 weights or .aligned.pqt
    w_chai = tmp_path / "weights" / "chai1"
    m_root = tmp_path / "msa_cache"
    with pytest.raises(RuntimeError, match="Chai-1 weights incomplete"):
        lg.verify_local_ready("chai1", w_chai, m_root, [SAMPLE_AB], msa_mode="cpu_cached")

    (w_chai / "models_v2").mkdir(parents=True)
    for idx in range(6):
        (w_chai / "models_v2" / f"m{idx}.pt").write_text("pt", encoding="utf-8")
    (w_chai / "conformers_v1.apkl").write_text("apkl", encoding="utf-8")
    with pytest.raises(RuntimeError, match="aligned.pqt"):
        lg.verify_local_ready("chai1", w_chai, m_root, [SAMPLE_AB], msa_mode="cpu_cached")

    (m_root / "chai1").mkdir(parents=True)
    (m_root / "chai1" / "abc.aligned.pqt").write_text("pqt", encoding="utf-8")
    ok_lt = lg.verify_local_ready("chai1", w_chai, m_root, [SAMPLE_AB], msa_mode="cpu_cached")
    assert ok_lt["weights_ok"] is True and ok_lt["n_pqt_files"] == 1


def test_modal_and_colab_preflight_gates(tmp_path: Path):
    # Modal OpenFold3 CPU preflight gate
    w_of3 = tmp_path / "of3_w"
    c_dir = tmp_path / "chains"
    with pytest.raises(RuntimeError, match="weights missing"):
        mp.check_openfold3_assets_on_disk(w_of3, c_dir, [SAMPLE_VHH])

    w_of3.mkdir()
    (w_of3 / "of3.pt").write_text("pt", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Missing 2 pre-computed .a3m"):
        mp.check_openfold3_assets_on_disk(w_of3, c_dir, [SAMPLE_VHH])

    c_dir.mkdir()
    for col in ("antigen_seq", "heavy_seq"):
        h = mp.seq_hash(SAMPLE_VHH[col])
        (c_dir / f"{h}.a3m").write_text(">101\nACDEFGHIKLMNPQRSTVWY\n", encoding="utf-8")
    info = mp.check_openfold3_assets_on_disk(w_of3, c_dir, [SAMPLE_VHH])
    assert info["verified_unique_msas"] == 2

    # Colab Pro strict cached MSA gate
    drive_cf = tmp_path / "cf_out"
    msa_cf = tmp_path / "cf_msa"
    drive_cf.mkdir()
    msa_cf.mkdir()
    with pytest.raises(RuntimeError, match="Missing pre-computed .a3m"):
        cc.verify_cached_msas_for_slice([SAMPLE_VHH], drive_cf, msa_cf, strict=True)

    cid = SAMPLE_VHH["complex_id"]
    (msa_cf / cid).mkdir()
    (msa_cf / cid / f"{cid}.a3m").write_text("#20,20\t1,1\n>101\t102\n" + "A" * 40 + "\n", encoding="utf-8")
    res_cf = cc.verify_cached_msas_for_slice([SAMPLE_VHH], drive_cf, msa_cf, strict=True)
    assert res_cf["cached_msas_ready"] == 1 and res_cf["missing_ids"] == []


def test_unified_single_msa_ssot_roundtrip_and_guards(tmp_path: Path):
    # 1. Legacy NVIDIA NIM JSON -> unified canonical .a3m (dedup + query first + length filter)
    q = "ACDEF"
    nim_json = {
        "Uniref30_2302": {
            "a3m": {
                "format": "a3m",
                "alignment": ">101\nACDEF\n>hit1\nACaaDYF\n>bad_len\nAC\n>hit1_dup\nACaaDYF\n",
                "rank": 0,
            }
        },
        "colabfold_envdb_202108": {
            "a3m": {
                "format": "a3m",
                "alignment": ">101\nACDEF\n>env1\nACDHF\n",
                "rank": 0,
            }
        },
    }
    a3m_out = mp.nim_msa_json_to_a3m(nim_json, q)
    recs = mp.parse_a3m_records(a3m_out)
    assert recs[0] == ("101", "ACDEF")
    assert [s for _, s in recs] == ["ACDEF", "ACaaDYF", "ACDHF"]

    # 2. Unified .a3m -> Boltz-2 NIM JSON strictly capped <= max_seqs (e.g. 5 out of 20)
    many_hits = [">101\nACDEF"] + [f">h{i}\n{chr(65 + (i % 20))}CDEF" for i in range(1, 20)]
    big_a3m = "\n".join(many_hits) + "\n"
    nim_capped = nim.a3m_to_nim_msa_dict(big_a3m, q, max_seqs=5)
    capped_a3m = nim_capped["Uniref30_2302"]["a3m"]["alignment"]
    assert len(nim.parse_a3m_records(capped_a3m)) == 5
    # Round-trip back to canonical .a3m preserves all 5 records
    assert len(mp.parse_a3m_records(nim.nim_msa_json_to_a3m(nim_capped, q))) == 5

    # 3. Colab Pro verifies & assembles multimer .a3m directly from unified chains/ (empty colabfold/)
    drive_cf = tmp_path / "cf_out"
    empty_cf_msa = tmp_path / "empty_colabfold_msa"
    chains_dir = tmp_path / "chains"
    drive_cf.mkdir()
    empty_cf_msa.mkdir()
    chains_dir.mkdir()
    for col in ("antigen_seq", "heavy_seq"):
        seq = SAMPLE_VHH[col]
        (chains_dir / f"{cc.seq_hash(seq)}.a3m").write_text(f">101\n{seq}\n>h1\n{seq}\n", encoding="utf-8")
    res_uni = cc.verify_cached_msas_for_slice(
        [SAMPLE_VHH], drive_cf, empty_cf_msa, strict=True, chains_dir=chains_dir
    )
    assert res_uni["cached_msas_ready"] == 1
    chain_paths = cc.has_all_chain_msas(chains_dir, SAMPLE_VHH)
    assert chain_paths is not None and len(chain_paths) == 2
    multi_a3m = cc.assemble_colabfold_multimer_a3m(
        [SAMPLE_VHH["antigen_seq"], SAMPLE_VHH["heavy_seq"]],
        [p.read_text(encoding="utf-8") for p in chain_paths],
    )
    assert f"#{len(SAMPLE_VHH['antigen_seq'])},{len(SAMPLE_VHH['heavy_seq'])}\t1,1" in multi_a3m

    # 4. Lightning AI verify_local_ready enforces .done_<hash> when chains/ exists
    w_chai = tmp_path / "w_chai"
    (w_chai / "models_v2").mkdir(parents=True)
    for i in range(6):
        (w_chai / "models_v2" / f"m{i}.pt").write_text("pt", encoding="utf-8")
    (w_chai / "conformers_v1.apkl").write_text("apkl", encoding="utf-8")
    m_root = tmp_path / "m_root"
    (m_root / "chains").mkdir(parents=True)
    (m_root / "chai1").mkdir(parents=True)
    (m_root / "chai1" / "dummy.aligned.pqt").write_text("pqt", encoding="utf-8")

    with pytest.raises(RuntimeError, match=r"\.done_<hash>"):
        lg.verify_local_ready("chai1", w_chai, m_root, [SAMPLE_VHH], msa_mode="cpu_cached")

    for col in ("antigen_seq", "heavy_seq"):
        h = lg.seq_hash(SAMPLE_VHH[col])
        (m_root / "chai1" / f".done_{h}").write_text("ok", encoding="utf-8")
    assert lg.verify_local_ready("chai1", w_chai, m_root, [SAMPLE_VHH], msa_mode="cpu_cached")["weights_ok"] is True


def test_load_rows_from_csv_spec_all_tiers(monkeypatch):
    monkeypatch.chdir(ROOT)
    rows_all = mp.load_rows_from_csv_spec("ALL")
    assert len(rows_all) == 41 + 130
    assert len(mp.load_rows_from_csv_spec("data/complexes_41.csv")) == 41


def test_lightning_rclone_default_home_and_chai1_deps(tmp_path: Path, monkeypatch):
    # Auto-detect ~/.config/rclone/rclone.conf when env vars are unset
    monkeypatch.delenv("RCLONE_CONF_TEXT", raising=False)
    monkeypatch.delenv("RCLONE_CONF", raising=False)
    monkeypatch.delenv("RCLONE_REMOTE", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    rdir = tmp_path / ".config" / "rclone"
    rdir.mkdir(parents=True)
    rconf = rdir / "rclone.conf"
    rconf.write_text("[gdrive_trung]\ntype = drive\ntoken = {}\n", encoding="utf-8")

    cpath, rroot, cleanup = lg.resolve_rclone("", "")
    assert cpath == str(rconf)
    assert rroot == "gdrive_trung:AbAg_Consensus_42"
    assert cleanup is False

    # check_chai1_prep_deps catches missing rclone or pyarrow/fastparquet
    with patch("scripts.lightning_gpu_companion.shutil.which", return_value="/usr/bin/rclone"):
        with patch("scripts.lightning_gpu_companion.importlib.util.find_spec", return_value=None):
            with pytest.raises(RuntimeError, match="pyarrow"):
                lg.check_chai1_prep_deps()


def test_modal_boltz2_preflight_and_cmd_builder(tmp_path: Path):
    w_b2 = tmp_path / "boltz2_w"
    c_dir = tmp_path / "chains"
    with pytest.raises(RuntimeError, match="Boltz-2 checkpoint missing"):
        mp.check_boltz2_assets_on_disk(w_b2, c_dir, [SAMPLE_VHH], min_ckpt_bytes=4)

    w_b2.mkdir()
    (w_b2 / "boltz2_conf.ckpt").write_bytes(b"ckpt_data")
    with pytest.raises(RuntimeError, match="mols/ directory missing"):
        mp.check_boltz2_assets_on_disk(w_b2, c_dir, [SAMPLE_VHH], min_ckpt_bytes=4)

    (w_b2 / "mols").mkdir()
    (w_b2 / "mols" / "ALA.pkl").write_bytes(b"mol")
    with pytest.raises(RuntimeError, match="Missing 2 pre-computed .a3m"):
        mp.check_boltz2_assets_on_disk(w_b2, c_dir, [SAMPLE_VHH], min_ckpt_bytes=4)

    c_dir.mkdir()
    for col in ("antigen_seq", "heavy_seq"):
        h = mp.seq_hash(SAMPLE_VHH[col])
        (c_dir / f"{h}.a3m").write_text(">101\nACDEFGHIKLMNPQRSTVWY\n", encoding="utf-8")
    info = mp.check_boltz2_assets_on_disk(w_b2, c_dir, [SAMPLE_VHH], min_ckpt_bytes=4)
    assert info["mols_ready"] is True and info["verified_unique_msas"] == 2

    cmd_cached = mp.build_boltz2_predict_cmd("/tmp/in.yaml", "/tmp/out", "/vol/weights/boltz2", 5, "cpu_cached", 42)
    assert "--model" in cmd_cached and "boltz2" in cmd_cached
    assert "--seed" in cmd_cached and "42" in cmd_cached
    assert "--use_msa_server" not in cmd_cached

    cmd_online = mp.build_boltz2_predict_cmd("/tmp/in.yaml", "/tmp/out", "/vol/weights/boltz2", 5, "inline_server", 42)
    assert "--use_msa_server" in cmd_online


def test_modal_boltz2_chunking_and_prediction_dir(tmp_path):
    mp = _load_modal_pipeline_with_stubs()
    rows = [{"complex_id": f"C{i:02d}"} for i in range(25)]
    chunks = mp.chunk_rows_for_boltz2(rows, chunk_size=10)
    assert [len(c) for c in chunks] == [10, 10, 5]

    out_dir = tmp_path / "out"
    pred_dir = out_dir / "boltz_results_b2_s0_c0" / "predictions" / "C01"
    pred_dir.mkdir(parents=True)
    (out_dir / "boltz_results_b2_s0_c0" / "processed").mkdir(parents=True)
    found = mp.find_boltz2_prediction_dir(out_dir, "C01")
    assert found == pred_dir
    assert mp.find_boltz2_prediction_dir(out_dir, "MISSING") is None
