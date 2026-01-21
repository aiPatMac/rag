import os
import sys
from dataclasses import dataclass
from typing import List
from dotenv import load_dotenv

load_dotenv(override=True)

@dataclass
class PathConfig:
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR: str = os.path.join(BASE_DIR, "data")
    RAW_DATA_DIR: str = os.path.join(DATA_DIR, "raw")
    PROCESSED_DATA_DIR: str = os.path.join(DATA_DIR, "processed") 
    DB_PATH: str = os.path.join(DATA_DIR, "chromadb")

    def ensure_dirs(self):
        for path in [self.DATA_DIR, self.RAW_DATA_DIR, self.PROCESSED_DATA_DIR, self.DB_PATH]:
            if not os.path.exists(path):
                os.makedirs(path)

@dataclass
class ModelConfig:
    ACTIVE_MODEL_TYPE: str = os.getenv("ACTIVE_MODEL_TYPE", "local")

    LOCAL_PROVIDER: str = os.getenv("LOCAL_PROVIDER", "ollama")
    LOCAL_MODEL_NAME: str = os.getenv("LOCAL_MODEL_NAME", "llama3")
    
    REMOTE_PROVIDER: str = os.getenv("REMOTE_PROVIDER", "")

    OPENAI_MODEL_NAME: str = os.getenv("OPENAI_MODEL_NAME", "") 
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

    # Future Providers (Placeholders for logic)
    # GOOGLE_MODEL_NAME: str = ...
    # AZURE_MODEL_NAME: str = ...
    
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.0"))
    EMBED_MODEL_NAME: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

@dataclass
class SplitterConfig:
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "0"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "0"))

@dataclass
class IngestionConfig:
    MAX_DEPTH: int = int(os.getenv("MAX_DEPTH", "0"))
    
    @property
    def TARGET_URLS(self) -> List[str]:
        _urls_str = os.getenv("TARGET_URLS", "")
        urls = [url.strip() for url in _urls_str.split(",") if url.strip()]
        return urls

@dataclass
class PromptConfig:
    WEBSITE_DESCRIPTION: str = os.getenv("WEBSITE_DESCRIPTION", "")
    RESPONSE_LANGUAGE: str = os.getenv("RESPONSE_LANGUAGE", "English")

@dataclass
class VectorDBConfig:
    TOP_K: int = int(os.getenv("RETRIEVAL_TOP_K", "0"))
    ACTIVE_TYPE: str = os.getenv("ACTIVE_VECTORSTORE_TYPE", "local")
    VECTORSTORE_COLLECTION_NAME: str = os.getenv("VECTORSTORE_COLLECTION_NAME", "")
    PROVIDER: str = "chroma" if ACTIVE_TYPE == "local" else os.getenv("VECTORSTORE_PROVIDER", "chroma") # Local is always Chroma
    CHROMA_HOST: str = os.getenv("CHROMA_SERVER_HOST", "")
    CHROMA_PORT: str = os.getenv("CHROMA_SERVER_PORT", "")
    CHROMA_AUTH_PROVIDER: str = os.getenv("CHROMA_AUTH_PROVIDER", "") 
    CHROMA_AUTH_CREDENTIALS: str = os.getenv("CHROMA_AUTH_CREDENTIALS", "")

    # Future Providers (Placeholders for logic)
    # PINECONE_API_KEY: str = ...
    # PINECONE_ENVIRONMENT: str = ...

@dataclass
class MemoryConfig:
    ACTIVE_TYPE: str = os.getenv("ACTIVE_MEMORY_TYPE", "local")
    REDIS_URL: str = os.getenv("REDIS_URL", "")
    DEFAULT_SESSION_ID: str = os.getenv("SESSION_ID", "default_session")

class Config:
    Paths = PathConfig()
    Models = ModelConfig()
    Splitter = SplitterConfig()
    Ingestion = IngestionConfig()
    Prompts = PromptConfig()
    Memory = MemoryConfig()
    VectorDB = VectorDBConfig() 

    @staticmethod
    def validate():
        missing = []
        invalid = []

        # General Settings

        if not Config.Ingestion.TARGET_URLS: missing.append("TARGET_URLS")
        if not Config.Prompts.WEBSITE_DESCRIPTION: missing.append("WEBSITE_DESCRIPTION")
        if not Config.Prompts.RESPONSE_LANGUAGE: missing.append("RESPONSE_LANGUAGE")
        if not Config.Models.EMBED_MODEL_NAME: missing.append("EMBEDDING_MODEL")
        if Config.Splitter.CHUNK_SIZE <= 0: missing.append("CHUNK_SIZE (> 0)")
        if Config.Ingestion.MAX_DEPTH <= 0: missing.append("MAX_DEPTH (> 0)")

        # Model Settings

        if Config.Models.ACTIVE_MODEL_TYPE not in ["local", "remote"]:
            invalid.append(f"ACTIVE_MODEL_TYPE ('{Config.Models.ACTIVE_MODEL_TYPE}' invalid. Use 'local' or 'remote')")
        
        if Config.Models.ACTIVE_MODEL_TYPE == "remote":
            if not Config.Models.REMOTE_PROVIDER: 
                missing.append("REMOTE_PROVIDER")
            
            elif Config.Models.REMOTE_PROVIDER == "openai":
                if not Config.Models.OPENAI_MODEL_NAME: missing.append("OPENAI_MODEL_NAME")
                if not Config.Models.OPENAI_API_KEY: missing.append("OPENAI_API_KEY")

            # Future Provider Checks (Placeholders for logic)
            
            else:
                invalid.append(f"REMOTE_PROVIDER ('{Config.Models.REMOTE_PROVIDER}' not supported. Only 'openai' available.)")

        elif Config.Models.ACTIVE_MODEL_TYPE == "local":
             if Config.Models.LOCAL_PROVIDER != "ollama":
                 invalid.append(f"LOCAL_PROVIDER ('{Config.Models.LOCAL_PROVIDER}' not supported. Only 'ollama' available.)")
             if not Config.Models.LOCAL_MODEL_NAME: missing.append("LOCAL_MODEL_NAME")

        # Vector Store Settings

        if Config.VectorDB.TOP_K <= 0: missing.append("RETRIEVAL_TOP_K (> 0)")
        if not Config.VectorDB.VECTORSTORE_COLLECTION_NAME: missing.append("VECTORSTORE_COLLECTION_NAME")

        if Config.VectorDB.ACTIVE_TYPE not in ["local", "remote"]:
             invalid.append(f"ACTIVE_VECTORSTORE_TYPE ('{Config.VectorDB.ACTIVE_TYPE}' invalid. Use 'local' or 'remote')")

        if Config.VectorDB.ACTIVE_TYPE == "remote":
            if Config.VectorDB.PROVIDER == "chroma":
                if not Config.VectorDB.CHROMA_HOST: missing.append("CHROMA_SERVER_HOST")
                if not Config.VectorDB.CHROMA_PORT: missing.append("CHROMA_SERVER_PORT")
                if not Config.VectorDB.CHROMA_AUTH_PROVIDER: missing.append("CHROMA_AUTH_PROVIDER")
                if not Config.VectorDB.CHROMA_AUTH_CREDENTIALS: missing.append("CHROMA_AUTH_CREDENTIALS")

            # Future Provider Checks (Placeholders for logic)

            else :
                invalid.append(f"VECTORSTORE_PROVIDER ('{Config.VectorDB.PROVIDER}' not supported. Only 'chroma' available.)")
            

        if Config.Memory.ACTIVE_TYPE not in ["local", "remote"]:
             invalid.append(f"ACTIVE_MEMORY_TYPE ('{Config.Memory.ACTIVE_TYPE}' invalid. Use 'local' or 'remote')")

        if Config.Memory.ACTIVE_TYPE == "remote":
            if not Config.Memory.REDIS_URL: missing.append("REDIS_URL")

        if missing or invalid:
            
            if missing:
                print("The following settings are MISSING in your .env file:")
                for err in missing:
                    print(f"  • {err}")
            
            if invalid:
                print("\nThe following settings have INVALID values:")
                for err in invalid:
                    print(f"  • {err}")
            
            print("\nPlease update your .env file and restart.")
            sys.exit(1)

    @staticmethod
    def initialize():
        Config.Paths.ensure_dirs()
        Config.validate()