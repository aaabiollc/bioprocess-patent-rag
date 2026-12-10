# Engineering & IP Compliance Standards

## IP Compliance & Technical Rigor
- **Mandatory Citations:** Every technical observation in generated landscape reports must include the exact patent identifier (e.g., `US_SAMPLE_001`) and the corresponding document section (`Technical Field`, `Specification`, or `Claims`).
- **Claim Scope Separation:** Prior-art synthesis must distinguish between **Independent Claims** (broadest legal protection, e.g., Claim 1) and **Dependent Claims** (narrower process embodiments, e.g., Claims 2–3).
- **Technical Scope Only:** All system outputs are strictly intended for early-stage R&D landscape exploration and technical prior-art discovery.
- **Legal Boundary:** Automated RAG outputs do not constitute formal legal advice, Freedom to Operate (FTO) clearance opinions, or patentability determinations. Formal legal opinions require review by registered patent counsel (**AAA Bio LLC**).

## System Architecture Standards
- **Node Modularity:** Keep query decomposition, hybrid retrieval, and report synthesis isolated as stateless LangGraph nodes with explicit `TypedDict` state contracts.
- **Zero-Data-Leakage / Offline-First:** Use local HuggingFace embeddings (`BAAI/bge-small-en-v1.5`) and local ChromaDB persistence so proprietary strain designs and process parameters never leave the host machine.
- **Chunk Traceability:** Preserve document-level and section-level metadata (`patent_id`, `section`) across vector and BM25 indexes to guarantee auditable citations.
