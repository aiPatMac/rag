from abc import ABC, abstractmethod
from typing import List, Any
from langchain_core.vectorstores import VectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from src.config import Config

class BaseVectorStore(ABC):

    def __init__(self):
        self.db_cfg = Config.VectorDB
        self.paths_cfg = Config.Paths
        self.model_cfg = Config.Models
        
        self.embedding_function = HuggingFaceEmbeddings(
            model_name=self.model_cfg.EMBED_MODEL_NAME
        )
        self.collection_name = self.db_cfg.VECTORSTORE_COLLECTION_NAME

    @abstractmethod
    def _get_vector_store(self) -> VectorStore:
        pass

    @abstractmethod
    def reset_collection(self):
        pass

    def get_retriever(self, k: int = None):
        if k is None:
            k = self.db_cfg.TOP_K
        
        vector_db = self._get_vector_store()
        return vector_db.as_retriever(search_kwargs={"k": k})

    def add_documents(self, chunks: List[Any]):
        if not chunks:
            print("No chunks to upload.")
            return

        vector_db = self._get_vector_store()
        print(f"Uploading {len(chunks)} chunks to '{self.collection_name}'...")
        vector_db.add_documents(documents=chunks)
        print("Upload complete.")