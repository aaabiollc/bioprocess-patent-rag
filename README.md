# BioPatent RAG: Bioprocess Prior-Art & Landscape Engine

**Automated prior-art retrieval and parameter extraction for precision fermentation, alternative proteins, and industrial biofuels.**

Standard keyword searches on USPTO or Google Patents fail in industrial biotechnology because critical process parameters (CPPs)—such as engineered microbial strains, feedstock carbon sources, bioreactor working volumes, and downstream recovery methods—are buried inside dense claim language and experimental examples.

This engine combines hybrid vector/keyword search with a multi-agent workflow to decompose technical R&D queries into structured bioprocess parameters, retrieve relevant patent claims, and generate citation-backed comparison tables.

---

## Business Impact & Use Cases

* **Accelerate Early-Stage R&D Screening:** Reduce initial patent landscape reviews from days of manual reading to minutes of structured querying before committing pilot-plant or wet-lab resources.
* **Parameter-Level Precision:** Isolate prior art based on specific operational constraints (e.g., *Pichia pastoris* / *Komagataella phaffii* recombinant casein or beta-lactoglobulin expression, TFF membrane fouling mitigation, or continuous multi-column capture) rather than broad keyword matches.
* **Zero-Data-Leakage Architecture:** Uses local BGE embeddings and ChromaDB so proprietary strain designs, media formulations, and unpublished process parameters never leave your local environment.

---

## System Architecture

```mermaid
flowchart TD
    A[Technical R&D Query] --> B[Query Decomposer Agent]
    B -->|Extracts Host, Scale, Unit Ops| C{Hybrid Retriever}
    C -->|Dense Vector: Local BGE| D[(ChromaDB)]
    C -->|Sparse Keyword: BM25| D
    D -->|Top-K Ranked Claims & Specs| E[Prior-Art Synthesizer Agent]
    E -->|Cross-checks Citations| F[Structured Landscape Matrix]
```

### Engineering Trade-offs & Design Decisions

* **Why Hybrid Search (BGE + BM25)?** Pure semantic search struggles with exact taxonomic reclassifications (e.g., *Pichia pastoris* vs. *Komagataella phaffii*), specific membrane materials (PES), and patent identifiers. Pairing local BGE embeddings with BM25 lexical matching ensures exact biological and chemical nomenclature is never lost.
* **Why Local Embeddings?** Alt-protein and biofuel R&D teams cannot risk leaking novel metabolic pathways or feedstock pretreatment conditions to third-party embedding APIs. Running BGE locally guarantees IP confidentiality out of the box.
* **Deterministic Citation Verification:** The Synthesizer agent is constrained to cite specific patent identifiers and claim/specification sections from the retrieved context to prevent hallucinated prior art.

---

## Quickstart & Sample Output

### 1. Environment Setup

```bash
git clone <https://github.com/aaabiollc/bioprocess-patent-rag>
cd biopatent-rag
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Ingest Sample Bioprocess Corpus & Run Analysis

```bash
# Vectorize sample precision fermentation & downstream processing briefs
python indexer.py

# Execute the LangGraph multi-agent workflow
python agent_graph.py --query "Precision fermentation of recombinant beta-lactoglobulin in Pichia pastoris above 10,000L using tangential flow filtration"
```

### Example Output Matrix

| Patent ID | Process Stage | Key Parameters | Relevance & Claim Overlap |
| :--- | :--- | :--- | :--- |
| **US_SAMPLE_001** | Upstream Fermentation | *Pichia pastoris*, 50,000L, DO 20–30%, pH 5.0 | **High:** Matches host strain and commercial bioreactor scale for recombinant bovine beta-lactoglobulin (Claims 1–3). |
| **US_SAMPLE_002** | Primary Recovery (TFF) | PES membrane, TMP pulsing 0.5–1.2 bar (300s) | **Moderate:** Adjacent biopharma TFF fouling mitigation regime directly relevant to downstream membrane concentration (Claims 1–3). |
| **US_SAMPLE_003** | Continuous Capture | 4-column PCC, Protein A resin, 2-min residence, 1M NaCl | **Low (White-Space):** Covers continuous affinity chromatography capture rather than membrane TFF (Claims 1–3). |
| **US_SAMPLE_004** | Formulation & Assembly | Alpha-s1/beta/kappa casein (4:4:1), pH 6.7, 150nm | **Adjacent:** Covers downstream synthetic dairy micelle assembly rather than upstream expression (Claims 1–3). |

---

## Repository Structure

* `indexer.py`: Parses patent briefs, chunks by claim and specification sections, and builds the hybrid ChromaDB/BM25 index.
* `agent_graph.py`: LangGraph state machine orchestrating the Decomposer, Retriever, and Synthesizer nodes.
* `sample_corpus/`: Curated subset of bioprocess patent briefs (`US_SAMPLE_001` through `US_SAMPLE_004`) covering upstream fermentation, TFF fouling mitigation, continuous chromatography, and synthetic casein micelle assembly.
* `tests/`: `pytest` suite validating parameter extraction accuracy and citation grounding.
* `Architechture.md`: Internal engineering standards and IP handling guardrails.

---

## Open-Core & Consulting Services

* **Open-Source Engine (This Repo):** Free for academic researchers, R&D scientists, and IP analysts conducting preliminary technical landscape exploration.
* **Formal FTO & Patent Strategy:** Automated RAG tools accelerate technical discovery, **not legal clearance**. For formal Freedom to Operate (FTO) opinions, white-space mapping, and patent drafting, contact **AAA Bio LLC**.
