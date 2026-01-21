import sys
sys.path.append(".")

from src.config import Config
from src.model.loader import LLMLoader

def test_llm_connection():
    Config.initialize()
    
    print(f"Testing Model: {Config.Models.ACTIVE_MODEL_TYPE}")

    try:
        loader = LLMLoader()
        llm = loader.get_llm()
        
        response = llm.invoke("Say 'System Operational'")
        print(f"Response: {response}")
        
    except Exception as e:
        print(f"Failure: {e}")

if __name__ == "__main__":
    test_llm_connection()