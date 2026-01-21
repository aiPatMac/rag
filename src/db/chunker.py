import os
import pickle
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import Config

class TextChunker:
    def __init__(self):
        self.splitter_cfg = Config.Splitter
        self.paths_cfg = Config.Paths

    def load_raw_files(self):
        raw_path = self.paths_cfg.RAW_DATA_DIR
        print(f"Loading raw files from: {raw_path}")
        
        loader = DirectoryLoader(
            raw_path, 
            glob="*.txt", 
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"}
        )
        
        try:
            documents = loader.load()
            print(f"Loaded {len(documents)} documents.")
            return documents
        except Exception as e:
            print(f"Error loading files: {e}")
            return []

    def chunk_documents(self, documents):
        if not documents:
            print("No documents to chunk.")
            return []
            
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.splitter_cfg.CHUNK_SIZE,
            chunk_overlap=self.splitter_cfg.CHUNK_OVERLAP
        )
        
        chunks = splitter.split_documents(documents)
        print(f"Split {len(documents)} docs into {len(chunks)} chunks.")
        return chunks

    def save_chunks(self, chunks):
        if not chunks:
            return
            
        output_path = os.path.join(self.paths_cfg.PROCESSED_DATA_DIR, "chunks.pkl")
        
        print(f"Saving chunks to: {output_path}")
        with open(output_path, "wb") as f:
            pickle.dump(chunks, f)
        print("Chunks saved successfully.")

if __name__ == "__main__":
    Config.initialize()
    chunker = TextChunker()
    docs = chunker.load_raw_files()
    chunks = chunker.chunk_documents(docs)
    chunker.save_chunks(chunks)