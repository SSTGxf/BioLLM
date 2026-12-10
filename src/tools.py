"""Yamanaka tool-augmented reasoning layer (Phase 3, step 1).

A small language model cannot reliably simulate cellular pathways
or predict experimental outcomes from its weights alone. So
Yamanaka does not guess: it calls real tools, and the answer is
grounded in what those tools return.

Tools in this module (all real, all free, no API key needed):
    pubmed_search / pubmed_abstract  NCBI PubMed (E-utilities)
    uniprot_lookup                   UniProt protein records
    geo_search / geo_series          NCBI Gene Expression Omnibus
    alphafold_lookup                 AlphaFold Database structures
    esmfold                          ESMFold structure prediction
    sequence_analysis                Local sequence stats and motifs
    pathway_simulate                 Small Boolean pathway simulator
    outcome_search                   Curated experiment outcomes
                                     (data/yamanaka/experiments.jsonl)

What this layer is and is not:
- It IS a working tool layer. The functions below call the real
  services and return real data, and `python src/tools.py ask
  "question"` combines them into a grounded answer.
- It is NOT the model calling tools by itself yet. A 50M
  parameter decoder cannot reliably emit tool calls. The
  command line (and later the Yamanaka UI view) invokes the
  tools around the model. Model-native tool calls are a later
  step, after the sequence model exists and can be trained with
  tool-call examples.

Usage:
    python src/tools.py pubmed "Yamanaka factors epigenetic reprogramming"
    python src/tools.py uniprot Q01860
    python src/tools.py geo "GSE5259"
    python src/tools.py alphafold P48431
    python src/tools.py analyze MAGHLASDFAFSPPPG
    python src/tools.py pathway pluripotency --steps 8
    python src/tools.py outcomes "UBX1325"
    python src/tools.py ask "What does OSK do in the eye?"
"""

import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UA = {"User-Agent": "BioLLM/1.0 (educational research tool)"}
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def _get(url, timeout=30):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _get_json(url, timeout=30):
    return json.loads(_get(url, timeout=timeout).decode("utf-8"))


# ---------------------------------------------------------------- PubMed

def pubmed_search(query, max_results=5):
    """Search PubMed, return [{pmid, title, journal, year}]."""
    params = urllib.parse.urlencode({
        "db": "pubmed", "term": query, "retmax": max_results,
        "retmode": "json", "sort": "relevance",
    })
    data = _get_json(f"{EUTILS}/esearch.fcgi?{params}")
    ids = data.get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []
    params = urllib.parse.urlencode({
        "db": "pubmed", "id": ",".join(ids), "retmode": "json",
    })
    summary = _get_json(f"{EUTILS}/esummary.fcgi?{params}")
    out = []
    for pmid in ids:
        rec = summary.get("result", {}).get(pmid, {})
        out.append({
            "pmid": pmid,
            "title": rec.get("title", ""),
            "journal": rec.get("fulljournalname", ""),
            "year": rec.get("pubdate", "")[:4],
        })
    return out


def pubmed_abstract(pmid):
    """Fetch the abstract text of one PubMed record."""
    params = urllib.parse.urlencode({
        "db": "pubmed", "id": pmid, "rettype": "abstract",
        "retmode": "text",
    })
    return _get(f"{EUTILS}/efetch.fcgi?{params}").decode("utf-8", "replace")


# ---------------------------------------------------------------- UniProt

def uniprot_lookup(accession):
    """Fetch a UniProt record: name, function, length, organism."""
    url = f"https://rest.uniprot.org/uniprotkb/{accession}.json"
    data = _get_json(url)
    protein = data.get("proteinDescription", {})
    rec_name = protein.get("recommendedName", {}).get("fullName", {}).get("value", "")
    comments = [c.get("texts", [{}])[0].get("value", "")
                for c in data.get("comments", [])
                if c.get("commentType") == "FUNCTION"]
    return {
        "accession": accession,
        "name": rec_name,
        "gene": (data.get("genes", [{}])[0].get("geneName", {})
                 .get("value", "")),
        "organism": data.get("organism", {}).get("scientificName", ""),
        "length": data.get("sequence", {}).get("length"),
        "function": comments[0][:500] if comments else "",
        "sequence": data.get("sequence", {}).get("value", ""),
    }


# ---------------------------------------------------------------- GEO

def geo_search(term, max_results=5):
    """Search GEO datasets (GSE series), return [{gse, title}]."""
    params = urllib.parse.urlencode({
        "db": "gds", "term": term, "retmax": max_results, "retmode": "json",
    })
    data = _get_json(f"{EUTILS}/esearch.fcgi?{params}")
    ids = data.get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []
    params = urllib.parse.urlencode({
        "db": "gds", "id": ",".join(ids), "retmode": "json",
    })
    summary = _get_json(f"{EUTILS}/esummary.fcgi?{params}")
    out = []
    for uid in ids:
        rec = summary.get("result", {}).get(uid, {})
        out.append({"uid": uid, "accession": rec.get("accession", ""),
                    "title": rec.get("title", "")})
    return out


def geo_series(gse):
    """Fetch a GEO series summary page (short text)."""
    url = ("https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc="
           + urllib.parse.quote(gse)
           + "&targ=self&form=text&view=brief")
    return _get(url).decode("utf-8", "replace")[:3000]


# ---------------------------------------------------------------- structures

def alphafold_lookup(accession):
    """AlphaFold Database entry: model URL and confidence scores."""
    url = f"https://alphafold.ebi.ac.uk/api/prediction/{accession}"
    data = _get_json(url)
    if not data:
        return {}
    entry = data[0]
    return {
        "accession": accession,
        "uniprot": entry.get("uniprotAccession"),
        "gene": entry.get("gene"),
        "model_url": entry.get("pdbUrl"),
        "cif_url": entry.get("cifUrl"),
        "plddt": entry.get("confidenceAvgScore"),
    }


def esmfold(sequence, timeout=180):
    """Predict a structure with ESMFold (ESM Atlas API).

    Returns the PDB text and the mean pLDDT confidence, computed
    from the B-factor column of the returned PDB. Slow for long
    sequences; keep inputs short (under ~400 residues).
    """
    url = "https://api.esmatlas.com/foldSequence/v1/pdb/"
    req = urllib.request.Request(
        url, data=sequence.encode(), headers={
            "Content-Type": "text/plain", **UA}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        pdb = r.read().decode("utf-8")
    plddts = []
    for line in pdb.splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            try:
                plddts.append(float(line[60:66]))
            except ValueError:
                pass
    mean_plddt = (sum(plddts) / len(plddts)) if plddts else None
    return {"pdb": pdb, "mean_plddt": mean_plddt, "n_ca": len(plddts)}


# ---------------------------------------------------------------- sequence

AA_WEIGHTS = {
    "A": 89.09, "R": 174.20, "N": 132.12, "D": 133.10, "C": 121.16,
    "E": 147.13, "Q": 146.15, "G": 75.07, "H": 155.16, "I": 131.17,
    "L": 131.17, "K": 146.19, "M": 149.21, "F": 165.19, "P": 115.13,
    "S": 105.09, "T": 119.12, "W": 204.23, "Y": 181.19, "V": 117.15,
}

# pKa values used for the isoelectric point estimate.
_PKA = {"N_term": 8.0, "C_term": 3.1, "K": 10.5, "R": 12.5,
        "H": 6.0, "D": 3.9, "E": 4.3, "C": 8.3, "Y": 10.1}


def _charge_at(seq, ph):
    def frac(pka, positive):
        ratio = 10 ** (ph - pka)
        return 1 / (1 + ratio) if positive else ratio / (1 + ratio)
    charge = frac(_PKA["N_term"], True) - frac(_PKA["C_term"], False)
    for aa in seq:
        if aa in ("K", "R", "H"):
            charge += frac(_PKA[aa], True)
        elif aa in ("D", "E", "C", "Y"):
            charge -= frac(_PKA[aa], False)
    return charge


def _isoelectric_point(seq):
    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _charge_at(seq, mid) > 0:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2, 2)


MOTIFS = {
    "NLS (nuclear localisation, K-K/R-x-K/R)": ("KK", "KR", "RK"),
    "C2H2 zinc finger (C-x2-4-C-x12-H-x3-5-H)": None,  # regex below
    "N-glycosylation (N-x-S/T, x not P)": None,
}


def sequence_analysis(sequence):
    """Local sequence stats: length, composition, MW, pI, motifs."""
    import re
    seq = "".join(c for c in sequence.upper() if c.isalpha())
    n = len(seq)
    counts = {aa: seq.count(aa) for aa in sorted(set(seq))}
    mw = round(sum(AA_WEIGHTS.get(aa, 110.0) for aa in seq)
               - 18.02 * max(0, n - 1), 1) if n else 0.0
    motifs = []
    if re.search(r"[KR]{2,}", seq):
        motifs.append("basic patch (possible nuclear localisation signal)")
    if re.search(r"C.{2,4}C.{12}H.{3,5}H", seq):
        motifs.append("C2H2 zinc finger")
    if re.search(r"N[^P][ST]", seq):
        motifs.append("N-glycosylation site (N-x-S/T)")
    if re.search(r"P.{2}P", seq):
        motifs.append("proline-rich region")
    return {
        "length": n,
        "composition": counts,
        "molecular_weight_da": mw,
        "isoelectric_point": _isoelectric_point(seq) if n else None,
        "motifs": motifs,
    }


# ---------------------------------------------------------------- pathways

# Boolean networks: each node is ON or OFF, each step updates from
# its regulators. These are teaching models, not kinetic
# simulations. They show the logic of a pathway, not real rates.
NETWORKS = {
    "pluripotency": {
        "description": "OSK reprogramming logic: OSK turns on the pluripotency network, p53 pushes the other way.",
        "nodes": ["OSK", "OCT4", "SOX2", "NANOG", "P53", "P21",
                  "PLURIPOTENT", "SENESCENT"],
        "rules": {
            "OCT4": lambda s: s["OSK"] or s["OCT4"],
            "SOX2": lambda s: s["OSK"] or s["SOX2"],
            "NANOG": lambda s: s["OCT4"] and s["SOX2"],
            "P53": lambda s: s["P53"] and not s["NANOG"],
            "P21": lambda s: s["P53"],
            "PLURIPOTENT": lambda s: s["NANOG"] and not s["P21"],
            "SENESCENT": lambda s: s["P21"] and not s["NANOG"],
            "OSK": lambda s: s["OSK"],
        },
        "initial": {"OSK": True, "OCT4": False, "SOX2": False,
                    "NANOG": False, "P53": True, "P21": False,
                    "PLURIPOTENT": False, "SENESCENT": False},
    },
    "senescence": {
        "description": "Senescence logic: DNA damage turns on p53 and p16, senolytics remove the senescent state.",
        "nodes": ["DAMAGE", "P53", "P16", "BCLXL", "SENESCENT", "SENOLYTIC"],
        "rules": {
            "P53": lambda s: s["DAMAGE"],
            "P16": lambda s: s["DAMAGE"] or s["P16"],
            "BCLXL": lambda s: s["SENESCENT"] and not s["SENOLYTIC"],
            "SENESCENT": lambda s: (s["P53"] or s["P16"]) and not s["SENOLYTIC"],
            "DAMAGE": lambda s: s["DAMAGE"],
            "SENOLYTIC": lambda s: s["SENOLYTIC"],
        },
        "initial": {"DAMAGE": True, "P53": False, "P16": False,
                    "BCLXL": False, "SENESCENT": False, "SENOLYTIC": False},
    },
}


def pathway_simulate(network, initial=None, steps=8):
    """Run a Boolean pathway network for a number of steps."""
    net = NETWORKS[network]
    state = dict(net["initial"])
    if initial:
        state.update(initial)
    trajectory = [dict(state)]
    for _ in range(steps):
        state = {node: bool(net["rules"][node](state))
                 for node in net["nodes"]}
        trajectory.append(dict(state))
    return {"network": network, "description": net["description"],
            "trajectory": trajectory}


# ---------------------------------------------------------------- outcomes

def outcome_search(query, path=None):
    """Search the curated experiment outcomes file."""
    path = path or os.path.join(ROOT, "data", "yamanaka", "experiments.jsonl")
    if not os.path.exists(path):
        return []
    q = query.lower()
    hits = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            hay = " ".join(str(v) for v in rec.values()).lower()
            if q in hay:
                hits.append(rec)
    return hits


# ---------------------------------------------------------------- ask

def ask(question):
    """Grounded answer: PubMed + outcomes + UniProt, in one place."""
    print(f"Question: {question}\n")
    papers = []
    try:
        papers = pubmed_search(question, max_results=3)
    except Exception as exc:
        print(f"(PubMed lookup failed: {exc})")
    if papers:
        print("PubMed:")
        for p in papers:
            print(f"  - {p['title']} ({p['journal']}, {p['year']}) "
                  f"PMID {p['pmid']}")
    else:
        print("PubMed: no results.")
    print()
    outcomes = outcome_search(question)
    if outcomes:
        print("Known experimental outcomes in this project's data:")
        for rec in outcomes[:5]:
            print(f"  - {rec.get('experiment')}: {rec.get('outcome')} "
                  f"[{rec.get('source', '')}]")
    else:
        print("Known outcomes: nothing in the curated data for this query.")
    print()
    print("Note: this is tool output, not a model prediction. Yamanaka "
          "grounds its answers in these lookups instead of guessing.")


# ---------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser(description="Yamanaka tool layer")
    sub = ap.add_subparsers(dest="tool", required=True)
    p = sub.add_parser("pubmed"); p.add_argument("query")
    p.add_argument("--max", type=int, default=5)
    p = sub.add_parser("abstract"); p.add_argument("pmid")
    p = sub.add_parser("uniprot"); p.add_argument("accession")
    p = sub.add_parser("geo"); p.add_argument("term")
    p.add_argument("--max", type=int, default=5)
    p = sub.add_parser("geoseries"); p.add_argument("gse")
    p = sub.add_parser("alphafold"); p.add_argument("accession")
    p = sub.add_parser("esmfold"); p.add_argument("sequence")
    p = sub.add_parser("analyze"); p.add_argument("sequence")
    p = sub.add_parser("pathway"); p.add_argument("network",
                                                   choices=list(NETWORKS))
    p.add_argument("--steps", type=int, default=8)
    p = sub.add_parser("outcomes"); p.add_argument("query")
    p = sub.add_parser("ask"); p.add_argument("question")
    args = ap.parse_args()

    try:
        if args.tool == "pubmed":
            print(json.dumps(pubmed_search(args.query, args.max), indent=2))
        elif args.tool == "abstract":
            print(pubmed_abstract(args.pmid))
        elif args.tool == "uniprot":
            print(json.dumps(uniprot_lookup(args.accession), indent=2))
        elif args.tool == "geo":
            print(json.dumps(geo_search(args.term, args.max), indent=2))
        elif args.tool == "geoseries":
            print(geo_series(args.gse))
        elif args.tool == "alphafold":
            print(json.dumps(alphafold_lookup(args.accession), indent=2))
        elif args.tool == "esmfold":
            res = esmfold(args.sequence)
            print(f"mean pLDDT: {res['mean_plddt']}, "
                  f"CA atoms: {res['n_ca']}")
            print(res["pdb"][:2000])
        elif args.tool == "analyze":
            print(json.dumps(sequence_analysis(args.sequence), indent=2))
        elif args.tool == "pathway":
            res = pathway_simulate(args.network, steps=args.steps)
            print(res["description"])
            for i, state in enumerate(res["trajectory"]):
                on = [k for k, v in state.items() if v]
                print(f"  step {i}: {', '.join(on) if on else '(all off)'}")
        elif args.tool == "outcomes":
            print(json.dumps(outcome_search(args.query), indent=2))
        elif args.tool == "ask":
            ask(args.question)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        print(f"tool call failed (network): {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
