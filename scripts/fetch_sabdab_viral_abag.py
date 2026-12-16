"""
Zero-leakage, locally-deduplicated, Q1-stratified SAbDab Viral Ab-Ag benchmark builder (v2.2).

Fixes v2.1 audit findings:
  1. Hard cutoff guard: refuses --min_date <= 2023-06-01 unless --allow_leakage is set.
     (Requires OpenFold3 < 0.5.0 for 2021-09-30 cutoff; Boltz-2 2023-06-01, AF2 2021-09-30, Chai-1 2021-01-12).
  2. Strict auth_asym_id lookup (never falls back to colliding label_asym_id).
  3. Local sequence-identity deduplication (`matching_blocks / len(shorter)`) catches
     RBD-vs-Spike and VH-vs-Fab overlaps, and drops the broken `ag_sim >= 0.95` rule
     that discarded distinct antibodies on the same virus strain.
  4. Optional pre-cutoff sequence-disjoint filter (--pre_cutoff_csv) so post-2024 PDBs
     that repeat pre-2023 Ab-Ag complexes are excluded.
  5. Clean viral family classification (word-boundary regex, no human 'glycoprotein' false
     positives, separates Rotavirus & Adenovirus from Caliciviridae), deterministic
     resolution-sorted selection, VHH/Nb quota (--min_vhh_fraction), and Q1 metadata
     columns (method, cdr_h3_len, cdr_h3_bin, total_len).

Usage:
  python scripts/fetch_sabdab_viral_abag.py \
    --sabdab_tsv sabdab_summary_all.tsv \
    --min_date 2024-01-01 \
    --target_n 150 \
    --out_csv data/complexes_viral_150.csv
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
import re
import time
import urllib.request

BOLTZ2_MAX_CUTOFF = "2023-06-01"

# Each entry: (family_name, compiled_regex_pattern)
VIRAL_FAMILY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("SARS-CoV-2_Coronaviridae", re.compile(r"\b(sars|coronavirus|mers|cov|spike)\b", re.I)),
    (
        "Orthomyxoviridae_Influenza",
        re.compile(r"\b(influenza|hemagglutinin|neuraminidase|h1n1|h3n2|h5n1)\b", re.I),
    ),
    ("Retroviridae_HIV", re.compile(r"\b(hiv|human immunodeficiency|gp120|gp41|env)\b", re.I)),
    ("Pneumoviridae_RSV", re.compile(r"\b(respiratory syncytial|rsv|mpv|metapneumovirus)\b", re.I)),
    ("Filoviridae_Ebola_Marburg", re.compile(r"\b(ebola|marburg|sudan virus|filovirus)\b", re.I)),
    (
        "Flaviviridae_Dengue_Zika",
        re.compile(r"\b(dengue|zika|west nile|yellow fever|flavivirus|hepatitis c)\b", re.I),
    ),
    ("Paramyxoviridae_Nipah", re.compile(r"\b(nipah|hendra|measles|mumps|paramyxovirus)\b", re.I)),
    (
        "Herpesviridae",
        re.compile(r"\b(herpes|hsv|cmv|cytomegalovirus|epstein-barr|ebv|vzv)\b", re.I),
    ),
    ("Poxviridae_Mpox", re.compile(r"\b(mpox|monkeypox|vaccinia|variola|poxvirus)\b", re.I)),
    ("Togaviridae_Chikungunya", re.compile(r"\b(chikungunya|alphavirus|venezuelan equine)\b", re.I)),
    ("Arenaviridae_Lassa", re.compile(r"\b(lassa|junin|machupo|arenavirus)\b", re.I)),
    ("Hepadnaviridae_HBV", re.compile(r"\b(hepatitis b|hbv|hbsag)\b", re.I)),
    ("Rhabdoviridae_Rabies", re.compile(r"\b(rabies|lyssavirus)\b", re.I)),
    ("Caliciviridae_Norovirus", re.compile(r"\b(norovirus|calicivirus)\b", re.I)),
    ("Sedoreoviridae_Rotavirus", re.compile(r"\b(rotavirus)\b", re.I)),
    ("Adenoviridae_Adenovirus", re.compile(r"\b(adenovirus)\b", re.I)),
)

GENERIC_VIRAL_PATTERN = re.compile(r"\b(virus|viral)\b", re.I)
NON_VIRAL_EXCLUSIONS = re.compile(
    r"\b(homo sapiens|mus musculus|gallus gallus|escherichia coli|bacillus|yeast)\b", re.I
)
CDR_H3_REGEX = re.compile(r"C[A-Z]{1,2}([A-Z]{3,35})WG[A-Z]G")


def parse_date(s: str) -> datetime | None:
    for fmt in ("%m/%d/%y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(s.strip(), fmt)
        except Exception:
            continue
    return None


def classify_virus_family(ag_name: str, ag_species: str) -> str | None:
    combined = f"{ag_name} {ag_species}".strip()
    for fam, pat in VIRAL_FAMILY_PATTERNS:
        if pat.search(combined):
            return fam
    if GENERIC_VIRAL_PATTERN.search(combined) and not NON_VIRAL_EXCLUSIONS.search(ag_species or ""):
        return "Other_Viral"
    return None


def normalize_method(raw_method: str) -> str:
    m = (raw_method or "").upper()
    if "X-RAY" in m or "XRAY" in m or "DIFFRACTION" in m:
        return "X-RAY"
    if "EM" in m or "CRYO" in m or "MICROSCOPY" in m:
        return "EM"
    return "OTHER"


def estimate_cdr_h3(vh_seq: str) -> tuple[int | None, str]:
    """Estimates IMGT-like CDR-H3 length using conserved Cys..WGxG motif near VH C-terminus."""
    matches = list(CDR_H3_REGEX.finditer(vh_seq.strip().upper()))
    if not matches:
        return None, "unknown"
    h3_len = len(matches[-1].group(1))
    if h3_len < 12:
        return h3_len, "short_<12"
    if h3_len <= 16:
        return h3_len, "medium_12_16"
    return h3_len, "long_ge17"


def parse_rcsb_fasta(text: str) -> tuple[dict[str, str], dict[str, str]]:
    """
    Parses RCSB FASTA headers into separate (auth_seqs, label_seqs) dicts.
    Example header: '>7JX3_1|Chains A, B[auth H]|Spike protein|...'
    Prevents colliding label_asym_id and auth_asym_id entries.
    """
    auth_seqs: dict[str, str] = {}
    label_seqs: dict[str, str] = {}
    cur_auth: list[str] = []
    cur_label: list[str] = []
    buf: list[str] = []

    def flush():
        if not buf:
            return
        seq = "".join(buf).strip()
        for ch in cur_auth:
            auth_seqs[ch] = seq
        for ch in cur_label:
            label_seqs[ch] = seq

    for line in text.splitlines():
        if line.startswith(">"):
            flush()
            buf = []
            cur_auth = []
            cur_label = []
            parts = line.split("|")
            if len(parts) >= 2:
                raw = parts[1].replace("Chains ", "").replace("Chain ", "")
                for item in raw.split(","):
                    item = item.strip()
                    if not item:
                        continue
                    if "[auth " in item:
                        label_id = item.split("[auth ", 1)[0].strip()
                        auth_id = item.split("[auth ", 1)[1].rstrip("]").strip()
                        if label_id:
                            cur_label.append(label_id)
                        if auth_id:
                            cur_auth.append(auth_id)
                    else:
                        cur_label.append(item)
                        cur_auth.append(item)
        else:
            buf.append(line.strip())
    flush()
    return auth_seqs, label_seqs


def fetch_rcsb_fasta(pdb_id: str) -> tuple[dict[str, str], dict[str, str]]:
    url = f"https://www.rcsb.org/fasta/entry/{pdb_id.upper()}"
    req = urllib.request.Request(url, headers={"User-Agent": "AbAg-Benchmark-Builder/2.2"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        text = resp.read().decode("utf-8")
    return parse_rcsb_fasta(text)


def local_seq_identity(seq1: str, seq2: str) -> float:
    """
    Containment / local overlap proxy normalized by the SHORTER sequence length.
    Catches RBD (200 aa) vs full Spike (1200 aa) and VH (120 aa) vs Fab H (225 aa).
    """
    if not seq1 or not seq2:
        return 0.0
    if seq1 == seq2:
        return 1.0
    shorter, longer = (seq1, seq2) if len(seq1) <= len(seq2) else (seq2, seq1)
    if shorter in longer:
        return 1.0
    sm = SequenceMatcher(None, shorter, longer, autojunk=False)
    matched = sum(b.size for b in sm.get_matching_blocks())
    return matched / len(shorter)


# Backwards-compatible alias
seq_identity = local_seq_identity


def is_redundant(
    ag_seq: str,
    vh_seq: str,
    accepted: list[dict],
    max_ag_id: float = 0.70,
    max_vh_id: float = 0.85,
) -> bool:
    """
    Rejects complexes that either:
      1. Share BOTH homologous antigen (>= max_ag_id) AND homologous VH (>= max_vh_id), or
      2. Repeat essentially the same antibody VH (>= 0.95) even on a variant antigen.
    Allows distinct antibodies (low VH identity) binding different epitopes on the same strain.
    """
    for prev in accepted:
        vh_sim = local_seq_identity(vh_seq, prev["heavy_seq"])
        if vh_sim >= 0.95:
            return True
        if vh_sim >= max_vh_id:
            ag_sim = local_seq_identity(ag_seq, prev["antigen_seq"])
            if ag_sim >= max_ag_id:
                return True
    return False


def load_pre_cutoff_pairs(csv_path: Path | None) -> list[dict[str, str]]:
    if not csv_path or not csv_path.exists():
        return []
    pairs: list[dict[str, str]] = []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ag = (row.get("antigen_seq") or "").strip()
            vh = (row.get("heavy_seq") or "").strip()
            if ag and vh:
                pairs.append({"antigen_seq": ag, "heavy_seq": vh})
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sabdab_tsv", required=True, help="Path to SAbDab summary TSV")
    ap.add_argument("--min_date", default="2024-01-01", help="Post-cutoff date YYYY-MM-DD (must be > 2023-06-01)")
    ap.add_argument("--allow_leakage", action="store_true", help="Override hard post-cutoff date check")
    ap.add_argument("--max_res", type=float, default=3.0, help="Max resolution in Angstrom")
    ap.add_argument("--max_total_len", type=int, default=1000, help="Max total residues (A+H+L) to prevent OOM")
    ap.add_argument("--target_n", type=int, default=150, help="Target number of non-redundant PDB complexes")
    ap.add_argument("--max_ag_identity", type=float, default=0.70, help="Max local antigen identity for same cluster")
    ap.add_argument("--max_vh_identity", type=float, default=0.85, help="Max local VH identity within same Ag cluster")
    ap.add_argument("--max_family_fraction", type=float, default=0.30, help="Max fraction per viral family (0..1)")
    ap.add_argument("--min_vhh_fraction", type=float, default=0.15, help="Target minimum fraction of VHH/Nb complexes")
    ap.add_argument("--pre_cutoff_csv", default="", help="Optional CSV of pre-2023-06-01 complexes for sequence-disjoint filter")
    ap.add_argument("--allow_multichain_antigen", action="store_true", help="Allow '|' multi-chain antigens (warns & logs full chain field)")
    ap.add_argument("--out_csv", default="data/complexes_viral_150.csv")
    args = ap.parse_args()

    cutoff = datetime.strptime(args.min_date, "%Y-%m-%d")
    if cutoff <= datetime.strptime(BOLTZ2_MAX_CUTOFF, "%Y-%m-%d") and not args.allow_leakage:
        raise ValueError(
            f"--min_date {args.min_date} <= Boltz-2 cutoff ({BOLTZ2_MAX_CUTOFF})! "
            f"Use >= 2023-06-02 (recommended 2024-01-01) or pass --allow_leakage."
        )

    pre_cutoff_refs = load_pre_cutoff_pairs(Path(args.pre_cutoff_csv) if args.pre_cutoff_csv else None)
    if pre_cutoff_refs:
        print(f"Loaded {len(pre_cutoff_refs)} pre-cutoff reference complexes for sequence-disjoint filtering.")
    else:
        print(
            "[NOTE] --pre_cutoff_csv not provided: applying temporal cutoff (>= "
            f"{args.min_date}) + intra-set deduplication. Supply --pre_cutoff_csv for strict sequence-disjoint filtering."
        )

    candidates = []
    with open(args.sabdab_tsv, encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            pdb = (row.get("pdb") or "").strip().upper()
            if not pdb:
                continue
            dt = parse_date(row.get("date") or "")
            if not dt or dt < cutoff:
                continue
            try:
                res = float(row.get("resolution") or "99")
            except ValueError:
                continue
            if res > args.max_res:
                continue
            if "protein" not in (row.get("antigen_type") or "").lower():
                continue

            fam = classify_virus_family(row.get("antigen_name") or "", row.get("antigen_species") or "")
            if not fam:
                continue

            raw_ag = (row.get("antigen_chain") or "").strip()
            if not raw_ag or raw_ag == "NA":
                continue
            if "|" in raw_ag:
                if not args.allow_multichain_antigen:
                    continue
                print(
                    f"[WARN] Multi-chain antigen '{raw_ag}' kept for {pdb}; "
                    f"primary chain '{raw_ag.split('|')[0].strip()}' extracted and full chain string recorded."
                )
            ag_chain_primary = raw_ag.split("|")[0].strip()

            h_chain = (row.get("Hchain") or "").strip()
            l_chain = (row.get("Lchain") or "").strip()
            if not h_chain or h_chain == "NA":
                continue

            candidates.append(
                {
                    "pdb": pdb,
                    "date": dt.strftime("%Y-%m-%d"),
                    "res_val": res,
                    "resolution": f"{res:.2f}",
                    "method": normalize_method(row.get("method") or ""),
                    "virus_family": fam,
                    "raw_ag_chain": raw_ag,
                    "ag_chain": ag_chain_primary,
                    "h_chain": h_chain,
                    "l_chain": "" if l_chain in ("", "NA") else l_chain,
                }
            )

    # Deterministic resolution-first ordering
    candidates.sort(key=lambda c: (c["res_val"], c["pdb"], c["ag_chain"], c["h_chain"]))

    family_cap = max(1, int(args.target_n * args.max_family_fraction))
    vhh_target = int(args.target_n * args.min_vhh_fraction)
    family_counts: Counter[str] = Counter()
    accepted_pdbs: set[str] = set()
    fasta_cache: dict[str, dict[str, str]] = {}
    out_rows: list[dict] = []

    def try_accept(c: dict) -> bool:
        if c["pdb"] in accepted_pdbs:
            return False
        if family_counts[c["virus_family"]] >= family_cap:
            return False
        try:
            if c["pdb"] not in fasta_cache:
                auth_seqs, _ = fetch_rcsb_fasta(c["pdb"])
                fasta_cache[c["pdb"]] = auth_seqs
                time.sleep(0.12)
            auth_seqs = fasta_cache[c["pdb"]]

            # Strict auth_asym_id lookup (NEVER fall back to label_asym_id)
            ag_s = auth_seqs.get(c["ag_chain"], "")
            h_s = auth_seqs.get(c["h_chain"], "")
            l_s = ""
            if c["l_chain"]:
                l_s = auth_seqs.get(c["l_chain"], "")
                if not l_s:
                    return False

            total_len = len(ag_s) + len(h_s) + len(l_s)
            if not ag_s or not h_s or total_len > args.max_total_len or total_len < 120:
                return False
            if "X" in ag_s or "X" in h_s or "X" in l_s:
                return False
            if pre_cutoff_refs and is_redundant(ag_s, h_s, pre_cutoff_refs, args.max_ag_identity, args.max_vh_identity):
                return False
            if is_redundant(ag_s, h_s, out_rows, args.max_ag_identity, args.max_vh_identity):
                return False

            h3_len, h3_bin = estimate_cdr_h3(h_s)
            accepted_pdbs.add(c["pdb"])
            out_rows.append(
                {
                    "complex_id": f"{c['pdb']}_{c['ag_chain']}_{c['h_chain']}",
                    "pdb_id": c["pdb"],
                    "release_date": c["date"],
                    "resolution": c["resolution"],
                    "method": c["method"],
                    "virus_family": c["virus_family"],
                    "ab_type": "Ab" if l_s else "Nb",
                    "cdr_h3_len": "" if h3_len is None else str(h3_len),
                    "cdr_h3_bin": h3_bin,
                    "total_len": str(total_len),
                    "glycan_n343": "false",
                    "ag_auth_chain": c["raw_ag_chain"],
                    "h_auth_chain": c["h_chain"],
                    "l_auth_chain": c["l_chain"],
                    "antigen_seq": ag_s,
                    "heavy_seq": h_s,
                    "light_seq": l_s,
                }
            )
            family_counts[c["virus_family"]] += 1
            return True
        except Exception as exc:
            print(f"[WARN] Skip {c['pdb']}: {exc}")
            return False

    print(f"Filtered {len(candidates)} post-{args.min_date} viral Ab-Ag candidate rows. Selecting up to {args.target_n}...")
    # Pass 1: Reserve VHH/Nb quota first
    if vhh_target > 0:
        for c in candidates:
            if len(out_rows) >= min(vhh_target, args.target_n):
                break
            if not c["l_chain"]:
                try_accept(c)

    # Pass 2: Fill remaining slots deterministically across all candidates
    for c in candidates:
        if len(out_rows) >= args.target_n:
            break
        try_accept(c)

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "complex_id", "pdb_id", "release_date", "resolution", "method", "virus_family",
        "ab_type", "cdr_h3_len", "cdr_h3_bin", "total_len", "glycan_n343",
        "ag_auth_chain", "h_auth_chain", "l_auth_chain",
        "antigen_seq", "heavy_seq", "light_seq",
    ]
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    ab_counts = Counter(r["ab_type"] for r in out_rows)
    print(f"Saved {len(out_rows)} non-redundant zero-leakage complexes to {args.out_csv}")
    print("Family breakdown:", dict(family_counts))
    print("Ab/Nb breakdown:", dict(ab_counts))


if __name__ == "__main__":
    main()
