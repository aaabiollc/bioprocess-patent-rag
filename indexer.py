import os
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import chromadb

class PatentIndexer:
    def __init__(self, storage_dir="./chroma_db", corpus_dir="./sample_corpus"):
        self.storage_dir = storage_dir
        self.corpus_dir = corpus_dir
        
        # Configure local embeddings
        Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
        Settings.llm = None # Offline-first, LLM handled by agent graph if needed
        
        self.db = chromadb.PersistentClient(path=self.storage_dir)
        self.chroma_collection = self.db.get_or_create_collection("patent_corpus")
        
        self.vector_store = ChromaVectorStore(chroma_collection=self.chroma_collection)
        self.storage_context = StorageContext.from_defaults(vector_store=self.vector_store)

    def index_documents(self):
        if not os.path.exists(self.corpus_dir):
            os.makedirs(self.corpus_dir)
            
        documents = SimpleDirectoryReader(self.corpus_dir).load_data()
        self.index = VectorStoreIndex.from_documents(
            documents, storage_context=self.storage_context
        )
        return self.index

    def get_retriever(self):
        if not hasattr(self, 'index'):
            self.index_documents()
        return self.index.as_retriever(similarity_top_k=3)

if __name__ == "__main__":
    indexer = PatentIndexer()
    indexer.index_documents()
    print("Indexing complete.")
