# Engineering and IP Rules: Bioprocess Patent RAG

## IP Compliance & Technical Rigor
- **Mandatory Citations:** Every technical claim or observation MUST include the exact patent/document ID (e.g., US_SAMPLE_001) and specific section/claim numbers.
- **Claim Scope Separation:** Analysis must clearly distinguish between **Independent Claims** (broadest protection) and **Dependent Claims** (specific embodiments).
- **Technical vs. Legal:** All outputs are generated for technical prior-art research and R&D landscape analysis ONLY.
- **Legal Disclaimer:** Outputs from this system do NOT constitute formal legal advice, FTO (Freedom to Operate) opinions, or patentability determinations. Users should consult qualified patent counsel for legal matters.

## Architecture Standards
- **Modularity:** Keep retriever, decomposer, and synthesizer logic separated via LangGraph nodes.
- **Deterministic Embeddings:** Ensure offline-first capability using local HuggingFace models or deterministic fallbacks when API keys are absent.
- **Traceability:** Maintain metadata links between vectorized chunks and source document sections for high-fidelity retrieval.
