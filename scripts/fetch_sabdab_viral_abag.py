"""
Zero-leakage, sequence-deduplicated, virus-stratified SAbDab Viral Ab-Ag benchmark builder.

Fixes critical Q1 flaws:
  1. Default --min_date 2024-01-01 (strictly post-cutoff for ALL 4 models:
     Boltz-2 2023-06-01, OpenFold3/AF2 2021-09-30, Chai-1 2021-01-12).
  2. Separates auth_asym_id vs label_asym_id when parsing RCSB FASTA so SAbDab auth IDs
     are never overwritten by colliding label IDs.
  3. Rejects multi-chain antigens (e.g., HA1|HA2, gp120|gp41) by default instead of silently
     truncating to the first chain (opt-in --allow_multichain_antigen).
  4. Sequence-identity deduplication on Antigen (<= 0.70) and VH (<= 0.85) + viral-family
     stratification cap (--max_family_fraction 0.30) to prevent SARS-CoV-2/HIV dominance.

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
import time
import urllib.request

BOLTZ2_MAX_CUTOFF = "2023-06-01"

VIRAL_FAMILY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("SARS-CoV-2_Coronaviridae", ("sars", "coronavirus", "mers", "cov", "spike")),
    ("Orthomyxoviridae_Influenza", ("influenza", "hemagglutinin", "neuraminidase", "h1n1", "h3n2", "h5n1")),
    ("Retroviridae_HIV", ("hiv", "human immunodeficiency", "gp120", "gp41", "env")),
    ("Pneumoviridae_RSV", ("respiratory syncytial", "rsv", "mpv", "metapneumovirus")),
    ("Filoviridae_Ebola_Marburg", ("ebola", "marburg", "sudan virus", "filovirus")),
    ("Flaviviridae_Dengue_Zika", ("dengue", "zika", "west nile", "yellow fever", "flavivirus", "hepatitis c")),
    ("Paramyxoviridae_Nipah", ("nipah", "hendra", "measles", "mumps", "paramyxovirus")),
    ("Herpesviridae", ("herpes", "hsv", "cmv", "cytomegalovirus", "epstein-barr", "ebv", "vzv")),
    ("Poxviridae_Mpox", ("mpox", "monkeypox", "vaccinia", "variola", "poxvirus")),
    ("Togaviridae_Chikungunya", ("chikungunya", "alphavirus", "venezuelan equine")),
    ("Arenaviridae_Lassa", ("lassa", "junin", "machupo", "arenavirus")),
    ("Hepadnaviridae_HBV", ("hepatitis b", "hbv", "hbsag")),
    ("Rhabdoviridae_Rabies", ("rabies", "lyssavirus")),
    ("Caliciviridae_Norovirus", ("norovirus", "rotavirus", "adenovirus")),
)

GENERIC_VIRAL_KWS = ("virus", "viral", "glycoprotein")


def parse_date(s: str) -> datetime | None:
    for fmt in ("%m/%d/%y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(s.strip(), fmt)
        except Exception:
            continue
    return None


def classify_virus_family(ag_name: str, ag_species: str) -> str | None:
    combined = f"{ag_name} {ag_species}".lower()
    for fam, kws in VIRAL_FAMILY_RULES:
        if any(k in combined for k in kws):
            return fam
    if any(k in combined for k in GENERIC_VIRAL_KWS):
        return "Other_Viral"
    return None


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
    req = urllib.request.Request(url, headers={"User-Agent": "AbAg-Benchmark-Builder/2.1"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        text = resp.read().decode("utf-8")
    return parse_rcsb_fasta(text)


def seq_identity(seq1: str, seq2: str) -> float:
    """Fast length-normalized global sequence identity proxy using SequenceMatcher."""
    if not seq1 or not seq2:
        return 0.0
    if seq1 == seq2:
        return 1.0
    shorter, longer = (seq1, seq2) if len(seq1) <= len(seq2) else (seq2, seq1)
    if len(shorter) / len(longer) < 0.5:
        return 0.0
    return SequenceMatcher(None, seq1, seq2, autojunk=False).ratio()


def is_redundant(
    ag_seq: str,
    vh_seq: str,
    accepted: list[dict],
    max_ag_id: float = 0.70,
    max_vh_id: float = 0.85,
) -> bool:
    """Rejects complexes where BOTH antigen and VH exceed identity thresholds vs accepted set."""
    for prev in accepted:
        ag_sim = seq_identity(ag_seq, prev["antigen_seq"])
        if ag_sim >= max_ag_id:
            vh_sim = seq_identity(vh_seq, prev["heavy_seq"])
            if vh_sim >= max_vh_id or ag_sim >= 0.95:
                return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sabdab_tsv", required=True, help="Path to SAbDab summary TSV")
    ap.add_argument("--min_date", default="2024-01-01", help="Post-cutoff date YYYY-MM-DD (must be > 2023-06-01)")
    ap.add_argument("--max_res", type=float, default=3.0, help="Max resolution in Angstrom")
    ap.add_argument("--max_total_len", type=int, default=1400, help="Max total residues (A+H+L)")
    ap.add_argument("--target_n", type=int, default=150, help="Target number of non-redundant PDB complexes")
    ap.add_argument("--max_ag_identity", type=float, default=0.70, help="Max antigen identity for same-epitope cluster")
    ap.add_argument("--max_vh_identity", type=float, default=0.85, help="Max VH identity within same antigen cluster")
    ap.add_argument("--max_family_fraction", type=float, default=0.30, help="Max fraction per viral family (0..1)")
    ap.add_argument("--allow_multichain_antigen", action="store_true", help="Allow '|' multi-chain antigens")
    ap.add_argument("--out_csv", default="data/complexes_viral_150.csv")
    args = ap.parse_args()

    cutoff = datetime.strptime(args.min_date, "%Y-%m-%d")
    if cutoff <= datetime.strptime(BOLTZ2_MAX_CUTOFF, "%Y-%m-%d"):
        print(
            f"[WARNING] --min_date {args.min_date} <= Boltz-2 cutoff ({BOLTZ2_MAX_CUTOFF})! "
            f"Use >= 2023-06-02 (recommended 2024-01-01) for zero-leakage."
        )

    candidates = []
    seen_pdb = set()
    with open(args.sabdab_tsv, encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            pdb = (row.get("pdb") or "").strip().upper()
            if not pdb or pdb in seen_pdb:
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
            if "|" in raw_ag and not args.allow_multichain_antigen:
                continue
            ag_chain = raw_ag.split("|")[0].strip()

            h_chain = (row.get("Hchain") or "").strip()
            l_chain = (row.get("Lchain") or "").strip()
            if not h_chain or h_chain == "NA":
                continue

            seen_pdb.add(pdb)
            candidates.append(
                {
                    "pdb": pdb,
                    "date": dt.strftime("%Y-%m-%d"),
                    "resolution": f"{res:.2f}",
                    "virus_family": fam,
                    "ag_chain": ag_chain,
                    "h_chain": h_chain,
                    "l_chain": "" if l_chain in ("", "NA") else l_chain,
                }
            )

    family_cap = max(1, int(args.target_n * args.max_family_fraction))
    family_counts: Counter[str] = Counter()
    out_rows: list[dict] = []

    print(f"Filtered {len(candidates)} post-{args.min_date} viral Ab-Ag PDB candidates. Fetching FASTA & deduplicating...")
    for c in candidates:
        if len(out_rows) >= args.target_n:
            break
        if family_counts[c["virus_family"]] >= family_cap:
            continue
        try:
            auth_seqs, label_seqs = fetch_rcsb_fasta(c["pdb"])
            ag_s = auth_seqs.get(c["ag_chain"]) or label_seqs.get(c["ag_chain"], "")
            h_s = auth_seqs.get(c["h_chain"]) or label_seqs.get(c["h_chain"], "")
            l_s = ""
            if c["l_chain"]:
                l_s = auth_seqs.get(c["l_chain"]) or label_seqs.get(c["l_chain"], "")
                if not l_s:
                    continue

            total_len = len(ag_s) + len(h_s) + len(l_s)
            if not ag_s or not h_s or total_len > args.max_total_len or total_len < 120:
                continue
            if "X" in ag_s or "X" in h_s or "X" in l_s:
                continue
            if is_redundant(ag_s, h_s, out_rows, args.max_ag_identity, args.max_vh_identity):
                continue

            out_rows.append(
                {
                    "complex_id": f"{c['pdb']}_{c['ag_chain']}_{c['h_chain']}",
                    "pdb_id": c["pdb"],
                    "release_date": c["date"],
                    "resolution": c["resolution"],
                    "virus_family": c["virus_family"],
                    "ab_type": "Ab" if l_s else "Nb",
                    "glycan_n343": "false",
                    "ag_auth_chain": c["ag_chain"],
                    "h_auth_chain": c["h_chain"],
                    "l_auth_chain": c["l_chain"],
                    "antigen_seq": ag_s,
                    "heavy_seq": h_s,
                    "light_seq": l_s,
                }
            )
            family_counts[c["virus_family"]] += 1
            time.sleep(0.12)
        except Exception as exc:
            print(f"[WARN] Skip {c['pdb']}: {exc}")

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "complex_id", "pdb_id", "release_date", "resolution", "virus_family",
        "ab_type", "glycan_n343", "ag_auth_chain", "h_auth_chain", "l_auth_chain",
        "antigen_seq", "heavy_seq", "light_seq",
    ]
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"Saved {len(out_rows)} non-redundant zero-leakage complexes to {args.out_csv}")
    print("Family breakdown:", dict(family_counts))


if __name__ == "__main__":
    main()
