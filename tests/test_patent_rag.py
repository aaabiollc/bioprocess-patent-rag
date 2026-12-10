import os
import shutil
import pytest

from agent_graph import create_patent_graph
from indexer import PatentIndexer


@pytest.fixture(scope="session")
def test_indexer():
    """Provides a single isolated PatentIndexer instance for the entire test session."""
    test_db_dir = "./test_chroma_db"
    if os.path.exists(test_db_dir):
        shutil.rmtree(test_db_dir, ignore_errors=True)

    indexer = PatentIndexer(
        storage_dir=test_db_dir,
        corpus_dir="./sample_corpus",
        collection_name="test_patent_corpus",
    )
    indexer.index_documents(force_reindex=True)
    yield indexer

    if os.path.exists(test_db_dir):
        shutil.rmtree(test_db_dir, ignore_errors=True)


def test_indexer_initialization_and_chunk_count(test_indexer):
    assert test_indexer is not None
    assert os.path.exists("./sample_corpus")
    assert test_indexer.chroma_collection.count() > 0


def test_hybrid_retriever_returns_ranked_docs(test_indexer):
    retriever = test_indexer.get_retriever(similarity_top_k=4)
    results = retriever.retrieve("Pichia pastoris recombinant beta-lactoglobulin 50,000L")
    assert len(results) > 0
    assert any("US_SAMPLE_001" in res.metadata.get("patent_id", "") for res in results)


def test_query_decomposer_extracts_bioprocess_parameters(test_indexer):
    app = create_patent_graph(indexer=test_indexer, top_k=4)
    query = "Precision fermentation of recombinant beta-lactoglobulin in Pichia pastoris above 10,000L using tangential flow filtration"
    result = app.invoke({"query": query})

    params = result["extracted_params"]
    assert params["host_organism"] == "Pichia pastoris (Komagataella phaffii)"
    assert params["target_product"] == "Recombinant bovine beta-lactoglobulin"
    assert "10,000L" in params["scale"]
    assert "Tangential Flow Filtration (TFF)" in params["unit_operations"]


def test_synthesizer_enforces_citations_claim_scope_and_disclaimer(test_indexer):
    app = create_patent_graph(indexer=test_indexer, top_k=4)
    query = "Tangential flow filtration transmembrane pressure pulsing on PES membrane"
    result = app.invoke({"query": query})

    report = result["final_report"]
    assert "# Bioprocess Prior-Art & Landscape Report" in report
    assert "US_SAMPLE_002" in report
    assert "Independent" in report or "Dependent" in report
    assert "AAA Bio LLC" in report
    assert "do not constitute formal legal advice" in report
