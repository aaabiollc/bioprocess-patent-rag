import os
from typing import TypedDict, List, Annotated
from langgraph.graph import StateGraph, END
from indexer import PatentIndexer

class AgentState(TypedDict):
    query: str
    decomposed_query: dict
    retrieved_docs: List[str]
    final_report: str

def query_decomposer(state: AgentState):
    """Splits a technical R&D query into process parameters."""
    query = state['query'].lower()
    # Mock decomposition logic for demonstration
    params = {
        "host_strain": "Pichia" if "pichia" in query or "yeast" in query else "Unknown",
        "scale": "Large" if "large" in query or "liters" in query else "Unknown",
        "unit_ops": []
    }
    if "tff" in query or "filtration" in query:
        params["unit_ops"].append("TFF")
    if "chromatography" in query:
        params["unit_ops"].append("Chromatography")
        
    return {"decomposed_query": params}

def hybrid_retriever(state: AgentState):
    """Queries the Chroma/LlamaIndex store for top-k matching patent claims."""
    indexer = PatentIndexer()
    retriever = indexer.get_retriever()
    
    # We can use the decomposed query to refine search if needed
    query = state['query']
    results = retriever.retrieve(query)
    
    docs = [f"Source: {res.metadata.get('file_name', 'Unknown')}\nContent: {res.text}" for res in results]
    return {"retrieved_docs": docs}

def prior_art_synthesizer(state: AgentState):
    """Outputs a structured markdown Prior-Art & White-Space Comparison Table."""
    docs = state['retrieved_docs']
    
    report = "# Prior-Art & White-Space Analysis Report\n\n"
    report += "## Executive Summary\nAnalysis of technical landscape based on retrieved documents.\n\n"
    report += "| Document ID | Technical Claim Summary | Citation / Section |\n"
    report += "|-------------|-------------------------|--------------------|\n"
    
    for doc in docs:
        lines = doc.split('\n')
        source = lines[0].replace("Source: ", "")
        content = lines[1].replace("Content: ", "")[:100] + "..."
        report += f"| {source} | {content} | Claims Section |\n"
    
    report += "\n\n**Note:** This is technical prior-art research, not formal legal advice.\n"
    report += "\n**Callout:** For custom FTO consulting, contact AAA Bio LLC.\n"
    
    return {"final_report": report}

def create_patent_graph():
    workflow = StateGraph(AgentState)
    
    workflow.add_node("query_decomposer", query_decomposer)
    workflow.add_node("hybrid_retriever", hybrid_retriever)
    workflow.add_node("prior_art_synthesizer", prior_art_synthesizer)
    
    workflow.set_entry_point("query_decomposer")
    workflow.add_edge("query_decomposer", "hybrid_retriever")
    workflow.add_edge("hybrid_retriever", "prior_art_synthesizer")
    workflow.add_edge("prior_art_synthesizer", END)
    
    return workflow.compile()

if __name__ == "__main__":
    app = create_patent_graph()
    result = app.invoke({"query": "What are the prior arts for mAb purification using Protein A and TFF?"})
    print(result['final_report'])
