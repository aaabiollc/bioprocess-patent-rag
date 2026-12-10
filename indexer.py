import os
import re
from pathlib import Path
from typing import Dict, List

import chromadb
from llama_index.core import (
    Document,
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.chroma import ChromaVectorStore


class PatentIndexer:
    def __init__(
        self,
        storage_dir: str = "./chroma_db",
        corpus_dir: str = "./sample_corpus",
        collection_name: str = "patent_corpus",
    ):
        self.storage_dir = storage_dir
        self.corpus_dir = corpus_dir
        self.collection_name = collection_name

        # Configure local BGE embeddings for zero-data-leakage IP security
        Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
        Settings.llm = None
        Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=64)

        self.db = chromadb.PersistentClient(path=self.storage_dir)
        self.chroma_collection = self.db.get_or_create_collection(self.collection_name)
        self.vector_store = ChromaVectorStore(chroma_collection=self.chroma_collection)
        self.storage_context = StorageContext.from_defaults(vector_store=self.vector_store)
        self.index = None
        self.nodes = []

    @staticmethod
    def _extract_patent_metadata(text: str, file_path: str) -> Dict[str, str]:
        """Parses structured patent headers from text files or falls back to filename."""
        filename = Path(file_path).stem

        patent_match = re.search(r"(?:Patent\s*ID|Publication)\s*:\s*([A-Z0-9,\-]+)", text, re.IGNORECASE)
        assignee_match = re.search(r"Assignee\s*:\s*(.+)", text, re.IGNORECASE)
        section_match = re.search(r"Section\s*:\s*(.+)", text, re.IGNORECASE)

        return {
            "patent_id": patent_match.group(1).strip() if patent_match else filename.upper(),
            "assignee": assignee_match.group(1).strip() if assignee_match else "Unassigned / Unknown",
            "section": section_match.group(1).strip() if section_match else "Claims & Specification",
            "file_name": Path(file_path).name,
        }

    def _load_and_parse_documents(self) -> List[Document]:
        if not os.path.exists(self.corpus_dir):
            os.makedirs(self.corpus_dir)
            return []

        raw_docs = SimpleDirectoryReader(self.corpus_dir).load_data()
        enriched_docs: List[Document] = []

        for doc in raw_docs:
            file_path = doc.metadata.get("file_path", doc.metadata.get("file_name", "unknown"))
            parsed_meta = self._extract_patent_metadata(doc.text, file_path)
            doc.metadata.update(parsed_meta)
            enriched_docs.append(doc)

        return enriched_docs

    def index_documents(self, force_reindex: bool = False):
        """Builds or loads the persistent vector index and parses nodes for BM25."""
        docs = self._load_and_parse_documents()
        if not docs:
            raise ValueError(f"No patent documents found in '{self.corpus_dir}'. Add .txt or .md briefs first.")

        self.nodes = Settings.node_parser.get_nodes_from_documents(docs)

        # Avoid duplicate embeddings if ChromaDB already has indexed chunks
        if self.chroma_collection.count() > 0 and not force_reindex:
            self.index = VectorStoreIndex.from_vector_store(
                self.vector_store, storage_context=self.storage_context
            )
        else:
            if force_reindex and self.chroma_collection.count() > 0:
                self.db.delete_collection(self.collection_name)
                self.chroma_collection = self.db.get_or_create_collection(self.collection_name)
                self.vector_store = ChromaVectorStore(chroma_collection=self.chroma_collection)
                self.storage_context = StorageContext.from_defaults(vector_store=self.vector_store)

            self.index = VectorStoreIndex(
                self.nodes, storage_context=self.storage_context
            )

        return self.index

    def get_retriever(self, similarity_top_k: int = 3):
        """Returns a Hybrid Retriever combining Dense BGE vectors and Sparse BM25 via Reciprocal Rank Fusion."""
        if self.index is None or not self.nodes:
            self.index_documents(force_reindex=False)

        vector_retriever = self.index.as_retriever(similarity_top_k=similarity_top_k)
        bm25_retriever = BM25Retriever.from_defaults(
            nodes=self.nodes, similarity_top_k=similarity_top_k
        )

        # Combine semantic and exact lexical search without needing an external LLM
        return QueryFusionRetriever(
            retrievers=[vector_retriever, bm25_retriever],
            similarity_top_k=similarity_top_k,
            num_queries=1,  # Set to 1 to run offline without LLM query generation
            mode="reciprocal_rerank",
            use_async=False,
        )


if __name__ == "__main__":
    indexer = PatentIndexer()
    indexer.index_documents(force_reindex=True)
    print(f"Indexing complete. Stored {indexer.chroma_collection.count()} chunks in '{indexer.storage_dir}'.")
