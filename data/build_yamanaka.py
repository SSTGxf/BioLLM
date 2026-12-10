"""Yamanaka data pipeline: pull real protein and pathway data.

Sources (all free, all listed with licenses in data/README.md):
- UniProt: OSKM factors plus 300 reviewed human proteins.
  Already fetched, see data/yamanaka/oskm_factors.fasta and
  human_background.fasta. This script does not re-fetch them.
- PDB: best experimental structures for the 15 reprogramming
  factors (PDBe best structures API), plus a sample of human
  PDB entries (RCSB search API). Output: pdb_sequences.fasta.
- KEGG: KGML pathway graphs for the key human pathways, and the
  amino acid sequence of every member gene. Output:
  pathway_sequences.fasta (members in pathway order) and
  pathways.json (pathway id, name, member genes).
- Reactome: participating molecules for key pathways.
  Output: reactome_pathways.json, and member sequences are
  added to pathway_sequences.fasta.
- Experiments: curated outcome records, hand written from the
  longevity notes. Already in data/yamanaka/experiments.jsonl.

Run: python data/build_yamanaka.py
The script is polite (sleeps between requests) and keeps
whatever it managed to fetch if a source fails, so a partial
run still produces usable data. Rerun it to fill gaps.
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "yamanaka")
UA = {"User-Agent": "BioLLM/1.0 (educational data pipeline)"}

FACTOR_ACCESSIONS = [
    "Q01860", "P48431", "O43474", "P01106", "Q9H9S0", "Q9H9Z2",
    "Q9UJQ4", "O95718", "O00482", "Q8NBF1", "Q9Y5W3", "Q13887",
    "Q9GZV8", "Q5T230", "Q7Z7J5",
]

# KEGG human pathways that matter for reprogramming and aging.
KEGG_PATHWAYS = {
    "hsa04550": "Signaling pathways regulating pluripotency of stem cells",
    "hsa04218": "Cellular senescence",
    "hsa04110": "Cell cycle",
    "hsa04115": "p53 signaling pathway",
    "hsa04150": "mTOR signaling pathway",
    "hsa04210": "Apoptosis",
    "hsa04010": "MAPK signaling pathway",
    "hsa04310": "Wnt signaling pathway",
    "hsa04350": "TGF-beta signaling pathway",
    "hsa04068": "FoxO signaling pathway",
    "hsa04140": "Autophagy",
    "hsa03030": "DNA replication",
    "hsa03430": "Mismatch repair",
    "hsa04151": "PI3K-Akt signaling pathway",
    "hsa04152": "AMPK signaling pathway",
    "hsa04211": "Longevity regulating pathway",
    "hsa04213": "Longevity regulating pathway, multiple species",
}

REACTOME_PATHWAYS = {
    "R-HSA-1640170": "Cell Cycle",
    "R-HSA-2559583": "Cellular Senescence",
    "R-HSA-73894": "DNA Repair",
    "R-HSA-109581": "Apoptosis",
    "R-HSA-195721": "Signaling by WNT",
    "R-HSA-2262752": "Cellular responses to stress",
    "R-HSA-162582": "Signal Transduction",
    "R-HSA-74160": "Gene expression (Transcription)",
}


def get(url, timeout=60, retries=3):
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as exc:
            print(f"  retry {i + 1} for {url[:80]}: {exc}")
            time.sleep(5 * (i + 1))
    return None


def write_fasta(path, records):
    """records: list of (header, sequence)."""
    with open(path, "w", encoding="utf-8") as f:
        for header, seq in records:
            f.write(f">{header}\n")
            for i in range(0, len(seq), 60):
                f.write(seq[i:i + 60] + "\n")
    print(f"wrote {path}: {len(records)} records")


def parse_fasta_text(text):
    records = []
    header, chunks = None, []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(chunks)))
            header, chunks = line[1:], []
        else:
            chunks.append(line)
    if header is not None:
        records.append((header, "".join(chunks)))
    return records


# ---------------------------------------------------------------- PDB

def fetch_pdb():
    print("== PDB ==")
    pdb_ids = []
    for acc in FACTOR_ACCESSIONS:
        data = get(f"https://www.ebi.ac.uk/pdbe/api/mappings/best_structures/{acc}")
        if not data:
            continue
        try:
            entries = json.loads(data)[acc]
        except (KeyError, ValueError):
            continue
        for entry in entries[:2]:
            pdb_ids.append(entry["pdb_id"].upper())
        time.sleep(1)
    print(f"  best structures for factors: {len(pdb_ids)} entries")

    # Sample of human PDB entries from RCSB search.
    query = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {"type": "terminal", "service": "text",
                 "parameters": {"attribute": "rcsb_entry_container_identifiers.entry_id",
                                "operator": "exists"}},
                {"type": "terminal", "service": "text",
                 "parameters": {"attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_name",
                                "operator": "exact_match", "value": "UniProt"}},
            ],
        },
        "request_options": {"paginate": {"start": 0, "rows": 100},
                            "results_content_type": ["experimental"]},
        "return_type": "entry",
    }
    req = urllib.request.Request(
        "https://search.rcsb.org/rcsbsearch/v2/query",
        data=json.dumps(query).encode(),
        headers={"Content-Type": "application/json", **UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            res = json.loads(r.read().decode())
        sample = [x["identifier"] for x in res.get("result_set", [])]
        pdb_ids.extend(sample)
        print(f"  RCSB sample: {len(sample)} entries")
    except Exception as exc:
        print(f"  RCSB search failed: {exc}")

    pdb_ids = sorted(set(pdb_ids))
    records = []
    for i in range(0, len(pdb_ids), 20):
        batch = pdb_ids[i:i + 20]
        text = get("https://www.rcsb.org/fasta/entry/"
                   + ",".join(batch))
        if text:
            records.extend(parse_fasta_text(text))
        time.sleep(2)
    write_fasta(os.path.join(OUT, "pdb_sequences.fasta"), records)
    return records


# ---------------------------------------------------------------- KEGG

def fetch_kegg():
    print("== KEGG ==")
    pathways = {}
    seq_records = []
    for pid, name in KEGG_PATHWAYS.items():
        kgml = get(f"https://rest.kegg.jp/get/{pid}/kgml")
        if not kgml:
            print(f"  {pid}: KGML fetch failed")
            continue
        try:
            root = ET.fromstring(kgml)
        except ET.ParseError:
            continue
        genes = []
        for entry in root.iter("entry"):
            if entry.get("type") != "gene":
                continue
            for gname in entry.get("name", "").split():
                if gname.startswith("hsa:"):
                    genes.append(gname[4:])
        genes = sorted(set(genes))
        pathways[pid] = {"name": name, "genes": genes}
        print(f"  {pid} {name}: {len(genes)} genes")
        # Bulk amino acid sequences for this pathway's genes.
        for j in range(0, len(genes), 50):
            chunk = genes[j:j + 50]
            text = get("https://rest.kegg.jp/get/"
                       + "+".join(f"hsa:{g}" for g in chunk) + "/aaseq")
            if text:
                for header, seq in parse_fasta_text(text):
                    m = re.match(r"hsa:(\d+)", header)
                    gid = m.group(1) if m else header
                    pos = genes.index(gid) if gid in genes else 99
                    seq_records.append(
                        (f"{pid}|pos{pos:02d}|hsa:{gid}", seq))
            time.sleep(1)
        time.sleep(1)
    with open(os.path.join(OUT, "pathways.json"), "w", encoding="utf-8") as f:
        json.dump(pathways, f, indent=2)
    write_fasta(os.path.join(OUT, "pathway_sequences.fasta"), seq_records)
    return pathways, seq_records


# ---------------------------------------------------------------- Reactome

def fetch_reactome():
    print("== Reactome ==")
    # Note: on the current ContentService, /data/event/{id} 404s.
    # The working routes are /data/query/enhanced/{stId} for one
    # event and /data/eventsHierarchy/9606 for the tree. The gene
    # lists come from the ReactomePathways GMT download.
    out = {}
    for rid, name in REACTOME_PATHWAYS.items():
        text = get(f"https://reactome.org/ContentService/data/query/enhanced/{rid}")
        if not text:
            print(f"  {rid}: fetch failed")
            continue
        try:
            event = json.loads(text)
        except ValueError:
            continue
        out[rid] = {
            "name": event.get("displayName", name),
            "stId": event.get("stId", rid),
            "type": event.get("className", ""),
            "gene_symbols": [],
        }
        print(f"  {rid} {out[rid]['name']}: event found")
        time.sleep(1)

    # Gene lists from the Reactome GMT file (one download, all
    # human pathways). Match gene symbols to sequences already
    # fetched from UniProt, and append those as Reactome records.
    import zipfile
    import io
    gmt_url = "https://reactome.org/download/current/ReactomePathways.gmt.zip"
    try:
        req = urllib.request.Request(gmt_url, headers=UA)
        with urllib.request.urlopen(req, timeout=120) as r:
            zf = zipfile.ZipFile(io.BytesIO(r.read()))
        gmt_name = [n for n in zf.namelist() if n.endswith(".gmt")][0]
        gmt_text = zf.read(gmt_name).decode("utf-8", "replace")
    except Exception as exc:
        print(f"  GMT download failed: {exc}")
        gmt_text = ""
    if gmt_text:
        for line in gmt_text.splitlines():
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            _name, stid = parts[0], parts[1]
            if stid in out:
                out[stid]["gene_symbols"] = parts[2:]
                print(f"  {stid}: {len(parts) - 2} genes from GMT")

    with open(os.path.join(OUT, "reactome_pathways.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # Map gene symbols to sequences we already have (UniProt
    # FASTA headers carry GN=GENE). Append matches as Reactome
    # pathway records so the sequence model sees them too.
    gene_to_seq = {}
    for fname in ("oskm_factors.fasta", "human_background.fasta",
                  "pdb_sequences.fasta"):
        path = os.path.join(OUT, fname)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for header, seq in parse_fasta_text(text):
            m = re.search(r"GN=([A-Za-z0-9_-]+)", header)
            if m:
                gene_to_seq.setdefault(m.group(1), seq)
    records = []
    for rid, info in out.items():
        for pos, gene in enumerate(info.get("gene_symbols", [])):
            seq = gene_to_seq.get(gene)
            if seq:
                records.append((f"{rid}|pos{pos:02d}|{gene}", seq))
    if records:
        existing = os.path.join(OUT, "pathway_sequences.fasta")
        with open(existing, "a", encoding="utf-8") as f:
            for header, seq in records:
                f.write(f">{header}\n")
                for j in range(0, len(seq), 60):
                    f.write(seq[j:j + 60] + "\n")
        print(f"  appended {len(records)} Reactome sequences")
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    fetch_pdb()
    fetch_kegg()
    fetch_reactome()
    print("done.")


if __name__ == "__main__":
    main()
