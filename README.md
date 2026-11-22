# Bioprocess Patent RAG

Hybrid Retrieval-Augmented Generation (RAG) and Multi-Agent Orchestration for bioprocess patent landscape and prior-art analysis.

## Architecture
```ascii
    +-------------------+
    | Technical Query   |
    +---------+---------+
              |
      [ Query Decomposer ] <--- Extract Process Params (Host, Scale, Unit Ops)
              |
      [ Hybrid Retriever ] <--- Query ChromaDB / LlamaIndex (Local BGE Embeddings)
              |
    [ Prior-Art Synthesizer ] <--- Generate Comparison Table with Citations
              |
    +---------v---------+
    | Structured Report |
    +-------------------+
```

## Open-Core Positioning
- **Free Prior-Art Explorer:** This repository provides the core RAG engine for technical R&D landscape analysis.
- **Paid FTO & Patent Drafting Consulting:** Contact **AAA Bio LLC** for formal Freedom to Operate (FTO) opinions, white-space strategy, and professional patent drafting.

## Installation
```bash
pip install -r requirements.txt
```

## Usage
Run the indexer to ingest the sample corpus:
```bash
python indexer.py
```
Run the agent graph:
```bash
python agent_graph.py
```

## Project Structure
- `GEMINI.md`: Engineering and IP guidelines.
- `indexer.py`: Document ingestion and vectorization.
- `agent_graph.py`: LangGraph multi-agent workflow.
- `sample_corpus/`: Realistic patent/technical briefs.
- `tests/`: Automated validation suite.
