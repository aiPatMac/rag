import sys
import os
sys.path.append(".")

from src.config import Config
from src.db.vectorstore import get_vectorstore_interface

def test_vector_db():
    Config.initialize()
    
    print(f"Testing Vector Store Type: {Config.VectorDB.ACTIVE_TYPE}")

    try:
        store = get_vectorstore_interface()
        retriever = store.get_retriever(k=1)
        
        query = "test"
        results = retriever.invoke(query)
        
        if results:
            print(f"Success: Retrieved {len(results)} chunks.")
            print(f"Snippet: {results[0].page_content[:100]}...")
        else:
            print("Connection OK, but no results found.")

    except Exception as e:
        print(f"Failure: {e}")

if __name__ == "__main__":
    test_vector_db()