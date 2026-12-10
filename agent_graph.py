import argparse
import re
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from indexer import PatentIndexer


class BioprocessParameters(BaseModel):
    host_organism: Optional[str] = Field(
        None, description="Expression host or microbial strain (e.g., Komagataella phaffii, Trichoderma reesei, Yarrowia lipolytica)"
    )
    target_product: Optional[str] = Field(
        None, description="Target molecule or output (e.g., beta-lactoglobulin, recombinant casein, cellulosic ethanol, lipids)"
    )
    feedstock: Optional[str] = Field(
        None, description="Carbon source or substrate (e.g., glucose, methanol-free, syngas, lignocellulosic hydrolysate)"
    )
    scale: Optional[str] = Field(
        None, description="Bioreactor volume or mode (e.g., >10,000L, continuous, fed-batch)"
    )
    unit_operations: List[str] = Field(
        default_factory=list, description="Downstream or fermentation unit ops (e.g., TFF, microfiltration, distillation, spray drying)"
    )


class RetrievedPatent(TypedDict):
    patent_id: str
    assignee: str
    section: str
    score: float
    text: str


class AgentState(TypedDict):
    query: str
    extracted_params: Dict[str, Any]
    expanded_query: str
    retrieved_docs: List[RetrievedPatent]
    final_report: str


def _extract_bioprocess_params(query: str) -> BioprocessParameters:
    """Extracts structured bioprocess parameters using domain-specific normalization."""
    q_lower = query.lower()

    # Taxonomic & strain normalization
    host = None
    if any(k in q_lower for k in ["komagataella", "pichia", "pastoris", "phaffii"]):
        host = "Komagataella phaffii (Pichia pastoris)"
    elif "trichoderma" in q_lower:
        host = "Trichoderma reesei"
    elif "yarrowia" in q_lower:
        host = "Yarrowia lipolytica"
    elif "clostridium" in q_lower:
        host = "Clostridium autoethanogenum"

    # Scale & volume regex extraction (e.g., 10,000L, 500 L, pilot scale)
    scale_match = re.search(r"([<>]?\s*\d[\d,]*\s*(?:l|liters|ml|gal)\b)", q_lower)
    scale = scale_match.group(1).upper() if scale_match else None
    if "continuous" in q_lower:
        scale = f"{scale} / Continuous" if scale else "Continuous"
    elif "fed-batch" in q_lower or "fed batch" in q_lower:
        scale = f"{scale} / Fed-Batch" if scale else "Fed-Batch"

    # Feedstock detection
    feedstock = None
    for substrate in ["glucose", "methanol-free", "syngas", "lignocellulosic", "glycerol", "sucrose"]:
        if substrate in q_lower:
            feedstock = substrate.capitalize()
            break

    # Unit operations mapping
    unit_op_map = {
        "TFF / Membrane Filtration": ["tff", "tangential flow", "microfiltration", "ultrafiltration", "uf/df"],
        "Chromatography": ["chromatography", "ion exchange", "affinity"],
        "Distillation / Stripping": ["distillation", "stripping", "pervaporation"],
        "Drying / Formulation": ["spray drying", "lyophilization"],
        "Gas Fermentation": ["gas fermentation", "bioreactor"],
    }
    unit_ops = [
        label for label, keywords in unit_op_map.items() if any(kw in q_lower for kw in keywords)
    ]

    return BioprocessParameters(
        host_organism=host,
        feedstock=feedstock,
        scale=scale,
        unit_operations=unit_ops,
    )


def query_decomposer(state: AgentState) -> Dict[str, Any]:
    """Decomposes R&D query into structured parameters and builds an expanded search string."""
    params = _extract_bioprocess_params(state["query"])
    param_dict = params.model_dump(exclude_none=True)

    # Enrich the retrieval query with normalized taxonomic synonyms and unit ops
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


def build_retriever_node(indexer: PatentIndexer):
    """Factory function to inject a pre-initialized PatentIndexer into the graph node."""
    retriever = indexer.get_retriever()

    def hybrid_retriever(state: AgentState) -> Dict[str, Any]:
        search_query = state.get("expanded_query") or state["query"]
        results = retriever.retrieve(search_query)

        structured_docs: List[RetrievedPatent] = []
        for res in results:
            meta = res.metadata or {}
            structured_docs.append({
                "patent_id": meta.get("patent_id", meta.get("file_name", "Unknown")),
                "assignee": meta.get("assignee", "Unassigned / Unknown"),
                "section": meta.get("section", "Claims / Spec"),
                "score": round(getattr(res, "score", 0.0) or 0.0, 3),
                "text": res.text.strip(),
            })

        return {"retrieved_docs": structured_docs}

    return hybrid_retriever


def prior_art_synthesizer(state: AgentState) -> Dict[str, Any]:
    """Synthesizes retrieved patents and extracted parameters into a citation-backed matrix."""
    params = state.get("extracted_params", {})
    docs = state.get("retrieved_docs", [])

    lines = [
        "# Bioprocess Prior-Art & Landscape Report",
        "",
        "## Extracted Process Parameters",
    ]

    if params:
        for key, val in params.items():
            formatted_val = ", ".join(val) if isinstance(val, list) else val
            if formatted_val:
                lines.append(f"- **{key.replace('_', ' ').title()}:** {formatted_val}")
    else:
        lines.append("- *No specific process constraints detected; ran broad semantic/lexical search.*")

    lines.extend([
        "",
        "## Prior-Art Comparison Matrix",
        "",
        "| Patent ID | Assignee | Relevance Score | Citation Section | Key Technical Overlap |",
        "| :--- | :--- | :---: | :--- | :--- |",
    ])

    if not docs:
        lines.append("| *No matching documents found* | — | — | — | — |")
    else:
        for doc in docs:
            clean_snippet = " ".join(doc["text"].split())[:140] + "..."
            lines.append(
                f"| **{doc['patent_id']}** | {doc['assignee']} | `{doc['score']}` | {doc['section']} | {clean_snippet} |"
            )

    lines.extend([
        "",
        "---",
        "*Disclaimer: Automated technical landscape analysis only; does not constitute a formal legal Freedom to Operate (FTO) opinion. For formal FTO clearance and white-space strategy, contact **AAA Bio LLC**.*",
    ])

    return {"final_report": "\n".join(lines)}


def create_patent_graph(indexer: Optional[PatentIndexer] = None):
    active_indexer = indexer or PatentIndexer()
    workflow = StateGraph(AgentState)

    workflow.add_node("query_decomposer", query_decomposer)
    workflow.add_node("hybrid_retriever", build_retriever_node(active_indexer))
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
        default="Precision fermentation of recombinant beta-lactoglobulin in Komagataella phaffii above 10,000L using tangential flow filtration",
        help="Technical R&D query describing host organism, scale, feedstock, or unit operations.",
    )
    args = parser.parse_args()

    app = create_patent_graph()
    result = app.invoke({"query": args.query})
    print(result["final_report"])
