import os
import shutil
import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from src.db.vectorstore.base import BaseVectorStore

class ChromaLocalVectorStore(BaseVectorStore):
    def _get_vector_store(self) -> Chroma:
        return Chroma(
            persist_directory=self.paths_cfg.DB_PATH,
            embedding_function=self.embedding_function,
            collection_name=self.collection_name
        )

    def reset_collection(self):
        db_dir = self.paths_cfg.DB_PATH
        if os.path.exists(db_dir):
            print(f"Deleting local DB directory: {db_dir}")
            shutil.rmtree(db_dir)
        else:
            print(f"Local DB directory not found: {db_dir}")

class ChromaRemoteVectorStore(BaseVectorStore):
    def __init__(self):
        super().__init__()

        self.settings = None
        if self.db_cfg.CHROMA_AUTH_CREDENTIALS:
            print(f"Enabling Auth ({self.db_cfg.CHROMA_AUTH_PROVIDER})")
            self.settings = Settings(
                chroma_client_auth_provider=self.db_cfg.CHROMA_AUTH_PROVIDER,
                chroma_client_auth_credentials=self.db_cfg.CHROMA_AUTH_CREDENTIALS
            )

        self.client = chromadb.HttpClient(
            host=self.db_cfg.CHROMA_HOST, 
            port=int(self.db_cfg.CHROMA_PORT),
            settings=self.settings
        )

    def _get_vector_store(self) -> Chroma:
        return Chroma(
            client=self.client,
            embedding_function=self.embedding_function,
            collection_name=self.collection_name
        )

    def reset_collection(self):
        try:
            print(f"Deleting remote collection: {self.collection_name}")
            self.client.delete_collection(self.collection_name)
        except Exception as e:
            print(f"Could not delete collection (it might not exist): {e}")