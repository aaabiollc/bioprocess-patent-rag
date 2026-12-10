BioPatent RAG: Bioprocess Prior-Art & Landscape Engine

Automated prior-art retrieval and parameter extraction for precision fermentation, alternative proteins, and industrial biofuels.
Standard keyword searches on USPTO or Google Patents fail in industrial biotechnology because critical process parameters (CPPs)—such as engineered microbial strains, feedstock carbon sources, titer/yield metrics, and downstream recovery methods—are buried inside dense claim language and experimental examples.
This engine combines hybrid vector/keyword search with a multi-agent workflow to decompose technical R&D queries into structured bioprocess parameters, retrieve relevant patent claims, and generate citation-backed comparison tables.

Business Impact & Use Cases

• Accelerate Early-Stage R&D Screening: Reduce initial patent landscape reviews from days of manual reading to minutes of structured querying before committing pilot-plant or wet-lab resources.
• Parameter-Level Precision: Isolate prior art based on specific operational constraints (e.g., Komagataella phaffii recombinant casein expression, Yarrowia lipolytica lipid accumulation on lignocellulosic hydrolysate, or continuous ethanol stripping) rather than broad keyword matches.
• Zero-Data-Leakage Architecture: Uses local BGE embeddings and ChromaDB so proprietary strain designs, media formulations, and unpublished process parameters never leave your local environment.

System Architecture

Show Code
Download diagram SVG

Engineering Trade-offs & Design Decisions

• Why Hybrid Search (BGE + BM25)? Pure semantic search struggles with exact taxonomic reclassifications (e.g., Pichia pastoris vs. Komagataella phaffii), specific enzyme EC numbers, and patent identifiers. Pairing local BGE embeddings with BM25 lexical matching ensures exact biological and chemical nomenclature is never lost.
• Why Local Embeddings? Alt-protein and biofuel R&D teams cannot risk leaking novel metabolic pathways or feedstock pretreatment conditions to third-party embedding APIs. Running BGE locally guarantees IP confidentiality out of the box.
• Deterministic Citation Verification: The Synthesizer agent is constrained to cite specific patent numbers and claim/paragraph IDs from the retrieved context to prevent hallucinated prior art.

Quickstart & Sample Output


1. Environment Setup

bash
git clone https://github.com/yourusername/biopatent-rag.git
cd biopatent-rag
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
Use code with caution.

2. Ingest Sample Bioprocess Corpus & Run Analysis

bash
# Vectorize sample precision fermentation & biofuel patent briefs
python indexer.py

# Execute the LangGraph multi-agent workflow
python agent_graph.py --query "Precision fermentation of recombinant beta-lactoglobulin in Komagataella phaffii above 10,000L using tangential flow filtration"
Use code with caution.

Example Output Matrix


Patent ID	Assignee	Production Host	Scale / Feedstock	Key Unit Operation	Relevance & Claim Overlap
US11,459,367
	Perfect Day	Trichoderma reesei	>10,000L / Glucose	Microfiltration + UF/DF	High: Discloses recombinant whey protein recovery via TFF at commercial scale (Claims 1, 7).
EP3,612,638
	Formo Bio	Komagataella phaffii	5,000L / Methanol-free	Ion Exchange + Spray Drying	Moderate: Matches host strain and target protein, but relies on chromatography over membrane TFF (Para. 0058).
US10,894,971
	LanzaTech	Clostridium autoethanogenum	Continuous / Syngas	Gas Fermentation + Distillation	Low (Reference): Included as benchmark for continuous gas-to-ethanol recovery unit ops.


Repository Structure

• indexer.py: Parses patent XML/text, chunks by claim and specification sections, and builds the hybrid ChromaDB/BM25 index.
• agent_graph.py: LangGraph state machine orchestrating the Decomposer, Retriever, and Synthesizer nodes.
• sample_corpus/: Curated subset of public industrial biotech patents (precision fermentation dairy/egg proteins, oleaginous yeast biofuels, cellulosic ethanol) for immediate testing.
• tests/: pytest suite validating parameter extraction accuracy and citation grounding.
• GEMINI.md: Internal engineering standards and IP handling guardrails.

Open-Core & Consulting Services

• Open-Source Engine (This Repo): Free for academic researchers, R&D scientists, and IP analysts conducting preliminary technical landscape exploration.
• Formal FTO & Patent Strategy: Automated RAG tools accelerate technical discovery, not legal clearance. For formal Freedom to Operate (FTO) opinions, white-space mapping, and patent drafting, contact AAA Bio LLC at [your-email@aaabiollc.com] or [your-website.com].
