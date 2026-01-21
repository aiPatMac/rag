import os
import pickle
from src.config import Config
from src.db.vectorstore.base import BaseVectorStore
from src.db.vectorstore.chroma_store import ChromaLocalVectorStore, ChromaRemoteVectorStore

def get_vectorstore_interface() -> BaseVectorStore:
    provider = Config.VectorDB.PROVIDER
    active_type = Config.VectorDB.ACTIVE_TYPE

    if active_type == 'local':
        print(f"Using Local Vector Store: {provider}")
        return ChromaLocalVectorStore()
    
    elif active_type == 'remote':
        print(f"Using Remote Vector Store: {provider}")
        if provider == "chroma":
            return ChromaRemoteVectorStore()
        
        # Future Provider Checks (Placeholders for logic)
        # elif provider == "pinecone": ...
        
        raise ValueError(f"Unsupported Remote Vector Store Provider: {provider}")
    else:
        raise ValueError(f"Invalid Vector Store Type: {active_type}")

def get_retriever(top_k: int = None):
    store = get_vectorstore_interface()
    return store.get_retriever(k=top_k)

class VectorDBBuilder:
    def __init__(self):
        self.store = get_vectorstore_interface()
        self.paths_cfg = Config.Paths

    def load_chunks(self):
        input_path = os.path.join(self.paths_cfg.PROCESSED_DATA_DIR, "chunks.pkl")
        if not os.path.exists(input_path):
            print(f"File not found: {input_path}")
            return []
        with open(input_path, "rb") as f:
            return pickle.load(f)

    def create_vector_db(self, chunks, clear_existing=True):
        if clear_existing:
            self.store.reset_collection()
        self.store.add_documents(chunks)