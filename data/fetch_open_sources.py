"""Fetch the open-knowledge sources for Sinclair v0.4.

v0.4 is the open-knowledge release: every source must permit AI
training and distribution. OpenStax is NOT used here (its terms
require prior written permission for LLM training).

Sources (all verified 2026-12-10):
  1. Wikipedia, curated biology articles (CC BY-SA 4.0).
     Covers genetics, neuroscience, cellular biology, biochemistry,
     physiology, evolution, ecology, microbiology, immunology,
     developmental biology, plant biology, and longevity
     (epigenetics, senescence, autophagy, reprogramming).
  2. Wikibooks General Biology (CC BY-SA 4.0).
  3. Bergtrom, Basic Cell and Molecular Biology (CC BY 4.0),
     via the LibreTexts PDF download.
  4. NIH/NIGMS "Inside the Cell" (public domain, US government).
     Best effort; skipped with a warning if it cannot be fetched.
  5. Seth's longevity notes and the decontaminated Q&A pairs are
     NOT fetched here; they already live in the repo and are added
     by data/build_corpus.py.

Excluded on license grounds:
  - Biofundamentals (Klymkowsky & Cooper): CC BY-NC-SA 3.0.
    The NonCommercial clause does not permit commercial
    distribution, so it is out of the open-knowledge release.
  - LibreTexts Biology as a whole: license mix (much CC BY-NC-SA)
    and it contains adapted OpenStax material.
  - OpenStax Biology 2e: LLM training needs prior written
    permission; that is v0.3's corpus, not v0.4's.

Outputs:
  data/open-sources/wikipedia.txt
  data/open-sources/wikibooks-general-biology.txt
  data/open-sources/bergtrom.txt
  data/open-sources/nih-inside-the-cell.txt  (if fetched)
  data/open-sources-raw.txt  (combined, with per-source headers)
  data/sources_manifest.json (origin, license, version/date,
    and character count for every dataset)

Usage:
    python3 data/fetch_open_sources.py
"""

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = HERE
OUT_DIR = os.path.join(DATA, "open-sources")
TODAY = "2026-12-10"

UA = {"User-Agent": "BioLLM/0.4 (open-knowledge corpus fetch; contact: SSTGxf)"}

WIKIPEDIA_TITLES = [
    # Genetics
    "Gene", "Allele", "DNA", "RNA", "Chromosome", "Mutation", "Heredity",
    "Genetic code", "Genome", "Genotype", "Phenotype", "DNA replication",
    "Transcription (biology)", "Translation (biology)", "Messenger RNA",
    "Transfer RNA", "Ribosome", "Meiosis", "Mitosis", "Punnett square",
    "Dominance (genetics)", "Genetic variation",
    # Neuroscience
    "Neuron", "Synapse", "Action potential", "Brain", "Neurogenesis",
    "Neurotransmitter", "Central nervous system", "Peripheral nervous system",
    "Cerebral cortex", "Axon", "Dendrite", "Myelin", "Glia", "Dopamine",
    "Serotonin", "Nervous system", "Spinal cord", "Neuroplasticity",
    # Cellular biology
    "Cell (biology)", "Mitochondrion", "Endoplasmic reticulum",
    "Golgi apparatus", "Lysosome", "Cytoskeleton", "Cell membrane",
    "Cytoplasm", "Cell nucleus", "Chloroplast", "Vacuole", "Cell division",
    "Apoptosis", "Cell signaling", "Organelle", "Prokaryote", "Eukaryote",
    "Cell theory", "Endocytosis", "Exocytosis", "Cellular respiration",
    # Biochemistry
    "Enzyme", "Protein", "Amino acid", "Adenosine triphosphate",
    "Metabolism", "Photosynthesis", "Glycolysis", "Lipid", "Carbohydrate",
    "Nucleic acid", "Catalyst", "Active site", "Gluconeogenesis",
    "Oxidative phosphorylation", "Protein structure",
    # Physiology
    "Homeostasis", "Endocrine system", "Circulatory system",
    "Respiratory system", "Digestive system", "Immune system", "Hormone",
    "Blood", "Heart", "Lung", "Kidney", "Liver", "Muscle", "Bone",
    "Human body", "Organ system",
    # Evolution and ecology
    "Evolution", "Natural selection", "Biodiversity", "Ecosystem",
    "Food chain", "Speciation", "Adaptation", "Fossil",
    "Population genetics", "Taxonomy (biology)",
    # Microbiology and immunology
    "Bacteria", "Virus", "Antibody", "Vaccine", "Pathogen", "Antibiotic",
    "Microbiology", "Fungus", "Archaea",
    # Immunology expansion (E002, Dec 11: coverage was thin)
    "Immunology", "Innate immune system", "Adaptive immune system",
    "T cell", "B cell", "Antigen", "Cytokine", "Inflammation",
    "Autoimmune disease", "Complement system", "Lymphocyte",
    "Macrophage", "Allergy", "Immunodeficiency",
    # Pharmacology (E002, Dec 11: coverage was thin)
    "Pharmacology", "Pharmacokinetics", "Pharmacodynamics",
    "Drug metabolism", "Bioavailability", "Biological half-life",
    "Agonist", "Receptor antagonist", "Enzyme inhibitor",
    "Therapeutic index", "Toxicology", "Clinical trial", "Placebo",
    # Scientific reasoning (E002, Dec 11: coverage was thin)
    "Scientific method", "Hypothesis", "Experiment",
    "Correlation does not imply causation", "Statistical significance",
    "Randomized controlled trial", "Scientific theory", "Confounding",
    "Replication (statistics)", "Control experiment",
    # Developmental biology
    "Stem cell", "Embryo", "Cellular differentiation", "Morphogenesis",
    "Developmental biology",
    # Plant biology
    "Plant", "Root", "Leaf", "Flower", "Seed", "Xylem", "Phloem",
    "Plant cell",
    # Longevity: epigenetics, senescence, autophagy, reprogramming
    "Ageing", "Epigenetics", "DNA methylation", "Cellular senescence",
    "Senolytic", "Autophagy", "Cellular reprogramming",
    "Induced pluripotent stem cell", "Yamanaka factors", "Telomere",
    "Longevity", "Caloric restriction", "MTOR", "Sirtuin",
    "Nicotinamide adenine dinucleotide", "Rejuvenation (aging)",
    "Hallmarks of aging",
]

BERGTROM_PDF_URL = "https://downloads.libretexts.org/api/v1/download/bio-16407/pdf"
BERGTROM_PAGE_URL = "https://bio.libretexts.org/Bookshelves/Cell_and_Molecular_Biology/Basic_Cell_and_Molecular_Biology_(Bergtrom)"
NIH_URL = "https://www.nigms.nih.gov/education/Inside-the-Cell"


def get(url, timeout=60, retries=6):
    """GET with retry on HTTP 429, honouring Retry-After.

    Shared egress IPs (for example Kaggle) hit Wikipedia rate limits
    on large batches. Back off and retry instead of failing the fetch.
    """
    import urllib.error
    delay = 5
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=UA)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == retries - 1:
                raise
            wait = delay
            retry_after = e.headers.get("Retry-After") if e.headers else None
            if retry_after:
                try:
                    wait = max(wait, int(retry_after))
                except ValueError:
                    pass
            print(f"  rate limited (429), waiting {wait}s "
                  f"(attempt {attempt + 1}/{retries})")
            time.sleep(wait)
            delay = min(delay * 2, 120)


def wiki_extracts(api_base, titles):
    """Fetch plain-text extracts for titles via the MediaWiki API.

    Whole-article extracts force exlimit to 1, so the API returns
    one extract per response and a continue token (excontinue).
    Follow the continuation until the batch is done.
    """
    out = {}
    # Small batches: 50-title batches triggered Wikipedia 429 rate
    # limits from shared egress IPs during the v0.4 Kaggle run.
    for i in range(0, len(titles), 10):
        batch = titles[i:i + 10]
        params = {
            "action": "query",
            "prop": "extracts",
            "explaintext": "1",
            "redirects": "1",
            "format": "json",
            "titles": "|".join(batch),
        }
        while True:
            url = api_base + "?" + urllib.parse.urlencode(params)
            data = json.loads(get(url).decode("utf-8"))
            pages = data.get("query", {}).get("pages", {})
            for pid, page in pages.items():
                if pid == "-1":
                    continue
                title = page.get("title", "")
                text = (page.get("extract") or "").strip()
                if text and title not in out:
                    out[title] = text
            cont = data.get("continue")
            if not cont:
                break
            params.update(cont)
            time.sleep(0.3)
        time.sleep(0.5)
    missing = [t for t in titles if t not in out]
    for t in missing:
        print(f"  missing/empty: {t}")
    return out


def wikibooks_general_biology():
    """All pages of the Wikibooks General Biology book."""
    api = "https://en.wikibooks.org/w/api.php"
    params = {
        "action": "query",
        "list": "allpages",
        "apprefix": "General Biology/",
        "apnamespace": "0",
        "aplimit": "500",
        "format": "json",
    }
    url = api + "?" + urllib.parse.urlencode(params)
    data = json.loads(get(url).decode("utf-8"))
    titles = [p["title"] for p in data.get("query", {}).get("allpages", [])]
    print(f"  wikibooks pages found: {len(titles)}")
    return wiki_extracts(api, titles)


def extract_pdf_text(pdf_bytes):
    """Extract text from a PDF using pdftotext, else pypdf, else fail."""
    tmp = os.path.join(OUT_DIR, "_bergtrom.pdf")
    with open(tmp, "wb") as f:
        f.write(pdf_bytes)
    # Try pdftotext first.
    try:
        out = subprocess.run(
            ["pdftotext", "-layout", tmp, "-"],
            capture_output=True, timeout=300)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.decode("utf-8", errors="ignore")
    except FileNotFoundError:
        pass
    # Fall back to pypdf.
    try:
        import pypdf
        reader = pypdf.PdfReader(tmp)
        parts = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
        text = "\n".join(parts)
        if text.strip():
            return text
    except Exception as e:
        print(f"  pypdf failed: {e}")
    return ""


def strip_html(html):
    text = re.sub(r"<script.*?</script>", " ", html, flags=re.S | re.I)
    text = re.sub(r"<style.*?</style>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"&gt;", ">", text)
    text = re.sub(r"&#?\w+;", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    manifest = {"retrieved": TODAY, "sources": []}

    # 1. Wikipedia.
    print("fetching Wikipedia articles...")
    wiki = wiki_extracts("https://en.wikipedia.org/w/api.php", WIKIPEDIA_TITLES)
    wiki_text = "\n\n".join(
        f"## {title}\n\n{text}" for title, text in sorted(wiki.items()))
    wiki_path = os.path.join(OUT_DIR, "wikipedia.txt")
    with open(wiki_path, "w", encoding="utf-8") as f:
        f.write(wiki_text)
    print(f"  wikipedia: {len(wiki)} articles, {len(wiki_text):,} chars")
    manifest["sources"].append({
        "name": "wikipedia",
        "origin": "https://en.wikipedia.org (MediaWiki API, curated article list)",
        "license": "CC BY-SA 4.0",
        "version": TODAY,
        "articles": len(wiki),
        "chars": len(wiki_text),
    })

    # 2. Wikibooks General Biology.
    print("fetching Wikibooks General Biology...")
    wb = wikibooks_general_biology()
    wb_text = "\n\n".join(
        f"## {title}\n\n{text}" for title, text in sorted(wb.items()))
    wb_path = os.path.join(OUT_DIR, "wikibooks-general-biology.txt")
    with open(wb_path, "w", encoding="utf-8") as f:
        f.write(wb_text)
    print(f"  wikibooks: {len(wb)} pages, {len(wb_text):,} chars")
    manifest["sources"].append({
        "name": "wikibooks-general-biology",
        "origin": "https://en.wikibooks.org/wiki/General_Biology",
        "license": "CC BY-SA 4.0",
        "version": TODAY,
        "pages": len(wb),
        "chars": len(wb_text),
    })

    # 3. Bergtrom (CC BY 4.0) via LibreTexts PDF.
    print("fetching Bergtrom PDF...")
    berg_text = ""
    pdf_tmp = os.path.join(OUT_DIR, "_bergtrom.pdf")
    try:
        if os.path.exists(pdf_tmp) and os.path.getsize(pdf_tmp) > 1_000_000:
            print("  reusing cached bergtrom pdf")
            with open(pdf_tmp, "rb") as f:
                pdf_bytes = f.read()
        else:
            pdf_bytes = get(BERGTROM_PDF_URL, timeout=300)
            print(f"  bergtrom pdf: {len(pdf_bytes):,} bytes")
        berg_text = extract_pdf_text(pdf_bytes)
        berg_text = re.sub(r"\s+", " ", berg_text).strip()
    except Exception as e:
        print(f"  bergtrom download failed: {e}")
    if berg_text:
        berg_path = os.path.join(OUT_DIR, "bergtrom.txt")
        with open(berg_path, "w", encoding="utf-8") as f:
            f.write(berg_text)
        print(f"  bergtrom: {len(berg_text):,} chars")
        manifest["sources"].append({
            "name": "bergtrom-basic-cell-and-molecular-biology",
            "origin": BERGTROM_PAGE_URL,
            "license": "CC BY 4.0",
            "version": TODAY,
            "chars": len(berg_text),
        })
    else:
        print("  WARNING: bergtrom text empty, skipping (corpus continues without it)")

    # 4. NIH "Inside the Cell" (public domain), best effort.
    print("fetching NIH Inside the Cell...")
    nih_text = ""
    try:
        html = get(NIH_URL, timeout=60).decode("utf-8", errors="ignore")
        nih_text = strip_html(html)
        # Keep only the main body: drop nav/boilerplate by length.
        if len(nih_text) < 2000:
            nih_text = ""
    except Exception as e:
        print(f"  nih fetch failed: {e}")
    if nih_text:
        nih_path = os.path.join(OUT_DIR, "nih-inside-the-cell.txt")
        with open(nih_path, "w", encoding="utf-8") as f:
            f.write(nih_text)
        print(f"  nih: {len(nih_text):,} chars")
        manifest["sources"].append({
            "name": "nih-inside-the-cell",
            "origin": NIH_URL,
            "license": "Public domain (US government work)",
            "version": TODAY,
            "chars": len(nih_text),
        })
    else:
        print("  WARNING: NIH text too short or fetch failed, skipping")

    # Combined raw file with per-source headers.
    parts = []
    for entry in manifest["sources"]:
        name = entry["name"]
        fname = {
            "wikipedia": "wikipedia.txt",
            "wikibooks-general-biology": "wikibooks-general-biology.txt",
            "bergtrom-basic-cell-and-molecular-biology": "bergtrom.txt",
            "nih-inside-the-cell": "nih-inside-the-cell.txt",
        }[name]
        with open(os.path.join(OUT_DIR, fname), encoding="utf-8") as f:
            parts.append(
                f"\n\n=== SOURCE: {name} | {entry['license']} | {entry['origin']} ===\n\n"
                + f.read())
    combined = "".join(parts).strip() + "\n"
    combined_path = os.path.join(DATA, "open-sources-raw.txt")
    with open(combined_path, "w", encoding="utf-8") as f:
        f.write(combined)
    manifest["combined_chars"] = len(combined)
    manifest["combined_file"] = "data/open-sources-raw.txt"
    with open(os.path.join(DATA, "sources_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"combined: {len(combined):,} chars -> {combined_path}")
    print("sources manifest -> data/sources_manifest.json")
    print("done.")


if __name__ == "__main__":
    main()
