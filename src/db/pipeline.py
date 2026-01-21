import sys
import os
sys.path.append(".") 

from src.config import Config
from src.db.ingest import WebIngestor
from src.db.chunker import TextChunker
from src.db.vectorstore import VectorDBBuilder

def run_data_pipeline():

    print("STARTING DATA PIPELINE")
    Config.initialize()
    
    raw_dir = Config.Paths.RAW_DATA_DIR

    if not os.listdir(raw_dir):
        print("Raw data not found. Running ingestion...")
        ingestor = WebIngestor()
        docs = ingestor.load_site(Config.Ingestion.TARGET_URLS)
        ingestor.save_raw_data(docs)
    else:
        print(f"Raw data found in '{raw_dir}'. Skipping ingestion.")
    
    chunks_file = os.path.join(Config.Paths.PROCESSED_DATA_DIR, "chunks.pkl")
    if not os.path.exists(chunks_file):
        print("Preprocessed chunks not found. Running chunker...")
        chunker = TextChunker()
        raw_docs = chunker.load_raw_files()
        chunks = chunker.chunk_documents(raw_docs)
        chunker.save_chunks(chunks)
    else:
        print(f"Preprocessed chunks found at '{chunks_file}'. Skipping chunking.")
    
    active_type = Config.VectorDB.ACTIVE_TYPE
    provider = Config.VectorDB.PROVIDER
    db_path = Config.Paths.DB_PATH
    
    should_run_db = False
    
    if active_type == "remote":
        print(f"Remote Vector Store ({provider}) configuration detected.")
        should_run_db = True
        
    elif active_type == "local":
        if not os.path.exists(db_path) or not os.listdir(db_path):
            print(f"Local Vector Store ({provider}) not found. Creating new database...")
            should_run_db = True
        else:
            print(f"Local Vector Store found at '{db_path}'. Skipping update.")

    if should_run_db:
        builder = VectorDBBuilder()
        chunks = builder.load_chunks()
        
        if chunks:
            builder.create_vector_db(chunks, clear_existing=True)
            # TODO: extend to support incremental updates, especially for remote DBs
        else:
            print("Warning: No chunks available to upload. Check previous steps.")
    
    print("DATA PIPELINE FINISHED")

if __name__ == "__main__":
    run_data_pipeline()