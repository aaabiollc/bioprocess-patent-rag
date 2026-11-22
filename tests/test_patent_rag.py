import pytest
import os
from indexer import PatentIndexer
from agent_graph import create_patent_graph

def test_indexer_initialization():
    indexer = PatentIndexer(storage_dir="./test_chroma_db", corpus_dir="./sample_corpus")
    assert indexer is not None
    assert os.path.exists("./sample_corpus")

def test_indexing_process():
    indexer = PatentIndexer(storage_dir="./test_chroma_db", corpus_dir="./sample_corpus")
    index = indexer.index_documents()
    assert index is not None

def test_agent_graph_execution():
    app = create_patent_graph()
    query = "What are the prior arts for mAb purification using Protein A and TFF?"
    result = app.invoke({"query": query})
    
    assert "final_report" in result
    assert "Prior-Art & White-Space Analysis Report" in result['final_report']
    assert "AAA Bio LLC" in result['final_report']
    assert "US_SAMPLE" in result['final_report']

@pytest.fixture(scope="session", autouse=True)
def cleanup_test_db():
    yield
    import shutil
    if os.path.exists("./test_chroma_db"):
        shutil.rmtree("./test_chroma_db", ignore_errors=True)
