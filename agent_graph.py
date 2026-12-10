import argparse
import logging
import re
from typing import Any, Dict, List, Optional, Tuple, TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from indexer import PatentIndexer

# Suppress verbose LlamaIndex MockLLM console output during offline CLI demos
logging.getLogger("llama_index.core.llm_predictor").setLevel(logging.ERROR)


class BioprocessParameters(BaseModel):
    host_organism: Optional[str] = Field(
        None,
        description="Expression host or microbial strain (e.g., Komagataella phaffii, Pichia pastoris)",
    )
    target_product: Optional[str] = Field(
        None,
        description="Target molecule or formulation (e.g., beta-lactoglobulin, casein micelles)",
    )
    feedstock: Optional[str] = Field(
        None,
        description="Carbon source or induction substrate (e.g., methanol, glucose, glycerol)",
    )
    scale: Optional[str] = Field(
        None,
        description="Bioreactor working volume or operating mode (e.g., >10,000L, 50,000L)",
    )
    unit_operations: List[str] = Field(
        default_factory=list,
        description="Upstream or downstream unit operations (e.g., TFF, PCC Chromatography)",
    )


class RetrievedPatent(TypedDict):
    patent_id: str
    section: str
    claim_scope: str
    score: float
    text: str


class AgentState(TypedDict):
    query: str
    extracted_params: Dict[str, Any]
    expanded_query: str
    retrieved_docs: List[RetrievedPatent]
    final_report: str


def _extract_bioprocess_params(query: str) -> BioprocessParameters:
    """Extracts structured bioprocess parameters with taxonomic and unit-op normalization."""
    q_lower = query.lower()

    host = None
    if any(k in q_lower for k in ["komagataella", "pichia", "pastoris", "phaffii"]):
        host = "Pichia pastoris (Komagataella phaffii)"
    elif "trichoderma" in q_lower:
        host = "Trichoderma reesei"
    elif "yarrowia" in q_lower:
        host = "Yarrowia lipolytica"

    target = None
    if "beta-lactoglobulin" in q_lower or "lactoglobulin" in q_lower:
        target = "Recombinant bovine beta-lactoglobulin"
    elif "casein" in q_lower or "micelle" in q_lower:
        target = "Synthetic casein micelles (alpha-s1, beta, kappa)"

    scale_match = re.search(r"([<>]?\s*\d[\d,]*\s*(?:l|liters|ml|gal)\b)", q_lower)
    scale = scale_match.group(1).strip().upper() if scale_match else None
    if "continuous" in q_lower:
        scale = f"{scale} / Continuous" if scale else "Continuous"
    elif "fed-batch" in q_lower or "fed batch" in q_lower:
        scale = f"{scale} / Fed-Batch" if scale else "Fed-Batch"

    feedstock = None
    for substrate in ["methanol", "glucose", "glycerol", "calcium phosphate"]:
        if substrate in q_lower:
            feedstock = substrate.capitalize()
            break

    unit_op_map = {
        "Tangential Flow Filtration (TFF)": ["tff", "tangential flow", "filtration", "pes", "tmp"],
        "Continuous Chromatography (PCC)": ["chromatography", "pcc", "counter-current", "resin"],
        "Micelle Assembly / Formulation": ["micelle", "assembly", "citrate"],
        "High-Density Fermentation": ["fermentation", "bioreactor", "do setpoint"],
    }
    unit_ops = [
        label for label, keywords in unit_op_map.items() if any(kw in q_lower for kw in keywords)
    ]

    return BioprocessParameters(
        host_organism=host,
        target_product=target,
        feedstock=feedstock,
        scale=scale,
        unit_operations=unit_ops,
    )


def _classify_section_and_claim_scope(text: str) -> Tuple[str, str]:
    """Identifies the source section and separates Independent vs. Dependent claims."""
    section = "Specification & Claims"
    if "## Claims" in text or re.search(r"(?m)^\s*1\.\s+A\s+", text):
        section = "Claims"
    elif "## Specification" in text:
        section = "Specification"
    elif "## Technical Field" in text:
        section = "Technical Field"

    has_independent = bool(re.search(r"(?m)^\s*1\.\s+", text))
    has_dependent = bool(re.search(r"(?m)^\s*[2-9]\.\s+The\s+\w+\s+of\s+claim\s+1", text, re.IGNORECASE))

    if has_independent and has_dependent:
        claim_scope = "Independent (Claim 1) + Dependent (Claims 2–3)"
    elif has_independent:
        claim_scope = "Independent (Claim 1)"
    elif has_dependent:
        claim_scope = "Dependent (Claims 2–3)"
    else:
        claim_scope = "Specification Disclosure (Non-Claim)"

    return section, claim_scope


def _clean_patent_id(raw_id: str) -> str:
    """Extracts short patent ID (e.g., US_SAMPLE_001) from longer filenames."""
    match = re.match(r"([A-Z]{2}_SAMPLE_\d+)", raw_id)
    return match.group(1) if match else raw_id


def _format_snippet(text: str, max_len: int = 125) -> str:
    """Strips Markdown headings so the table snippet shows actual technical content."""
    body_lines = [
        line.strip()
        for line in text.splitlines()
        if not line.strip().startswith("#") and line.strip()
    ]
    clean_text = " ".join(body_lines)
    return (clean_text[:max_len] + "...") if len(clean_text) > max_len else clean_text


def query_decomposer(state: AgentState) -> Dict[str, Any]:
    """Node 1: Decomposes R&D query into structured CPPs and builds an expanded search query."""
    params = _extract_bioprocess_params(state["query"])
    param_dict = params.model_dump(exclude_none=True)

    enrichment_terms = [
        val if isinstance(val, str) else " ".join(val)
        for val in param_dict.values()
        if val
    ]
    expanded_query = f"{state['query']} {' '.join(enrichment_terms)}".strip()

    return {
        "extracted_params": param_dict,
        "expanded_query": expanded_query,
    }


def build_retriever_node(indexer: PatentIndexer, top_k: int = 4):
    """Node 2 Factory: Injects a pre-initialized PatentIndexer for hybrid BGE + BM25 retrieval."""
    retriever = indexer.get_retriever(similarity_top_k=top_k)

    def hybrid_retriever(state: AgentState) -> Dict[str, Any]:
        search_query = state.get("expanded_query") or state["query"]
        results = retriever.retrieve(search_query)

        structured_docs: List[RetrievedPatent] = []
        for res in results:
            meta = res.metadata or {}
            text = res.text.strip()
            detected_section, claim_scope = _classify_section_and_claim_scope(text)
            raw_id = meta.get("patent_id", meta.get("file_name", "Unknown"))

            structured_docs.append({
                "patent_id": _clean_patent_id(raw_id),
                "section": (
                    meta.get("section")
                    if meta.get("section") not in (None, "Claims & Specification")
                    else detected_section
                ),
                "claim_scope": claim_scope,
                "score": round(getattr(res, "score", 0.0) or 0.0, 4),
                "text": text,
            })

        return {"retrieved_docs": structured_docs}

    return hybrid_retriever


def prior_art_synthesizer(state: AgentState) -> Dict[str, Any]:
    """Node 3: Synthesizes retrieved prior art into a citation-backed matrix with claim scope separation."""
    params = state.get("extracted_params", {})
    docs = state.get("retrieved_docs", [])

    lines = [
        "# Bioprocess Prior-Art & Landscape Report",
        "",
        "## Extracted Critical Process Parameters (CPPs)",
    ]

    if params:
        for key, val in params.items():
            formatted_val = ", ".join(val) if isinstance(val, list) else val
            if formatted_val:
                lines.append(f"- **{key.replace('_', ' ').title()}:** {formatted_val.strip()}")
    else:
        lines.append("- *No specific process constraints detected; executed broad hybrid search.*")

    lines.extend([
        "",
        "## Prior-Art Comparison Matrix",
        "",
        "| Rank | Patent ID | RRF Score | Cited Section | Claim Scope | Technical Disclosure Summary |",
        "| :---: | :--- | :---: | :--- | :--- | :--- |",
    ])

    if not docs:
        lines.append("| — | *No matching documents found* | — | — | — | — |")
    else:
        for idx, doc in enumerate(docs, start=1):
            clean_snippet = _format_snippet(doc["text"])
            lines.append(
                f"| **#{idx}** | **{doc['patent_id']}** | `{doc['score']:.4f}` | {doc['section']} | {doc['claim_scope']} | {clean_snippet} |"
            )

    lines.extend([
        "",
        "---",
        "*Disclaimer: Automated technical prior-art discovery only. Outputs do not constitute formal legal advice, Freedom to Operate (FTO) clearance, or patentability opinions. Consult registered patent counsel at **AAA Bio LLC** for formal FTO opinions and patent drafting.*",
    ])

    return {"final_report": "\n".join(lines)}


def create_patent_graph(indexer: Optional[PatentIndexer] = None, top_k: int = 4):
    active_indexer = indexer or PatentIndexer()
    workflow = StateGraph(AgentState)

    workflow.add_node("query_decomposer", query_decomposer)
    workflow.add_node("hybrid_retriever", build_retriever_node(active_indexer, top_k=top_k))
    workflow.add_node("prior_art_synthesizer", prior_art_synthesizer)

    workflow.set_entry_point("query_decomposer")
    workflow.add_edge("query_decomposer", "hybrid_retriever")
    workflow.add_edge("hybrid_retriever", "prior_art_synthesizer")
    workflow.add_edge("prior_art_synthesizer", END)

    return workflow.compile()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Bioprocess Prior-Art & Landscape Analysis")
    parser.add_argument(
        "--query",
        type=str,
        default="Precision fermentation of recombinant beta-lactoglobulin in Pichia pastoris above 10,000L using tangential flow filtration",
        help="Technical R&D query describing host strain, target protein, scale, or unit operations.",
    )
    parser.add_argument(
    "--top-k",
    type=int,
    default=4,
    help="Number of top-ranked patent chunks to retrieve (default: 4).",
    )
    args = parser.parse_args()

    app = create_patent_graph(top_k=args.top_k)
    result = app.invoke({"query": args.query})
    print(result["final_report"])

