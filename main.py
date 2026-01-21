import sys
import argparse
import subprocess
from src.db.pipeline import run_data_pipeline 
from src.rag.engine import ChatEngine

def run_tests():
    print("RUNNING SYSTEM DIAGNOSTICS")
    
    try:
        subprocess.run([sys.executable, "tests/test_db.py"], check=True)
        subprocess.run([sys.executable, "tests/test_model.py"], check=True)
        return True
    except subprocess.CalledProcessError:
        print("\nTESTS FAILED. Please check the errors above.")
        return False
    except Exception as e:
        print(f"\nError running tests: {e}")
        return False

def run_cli():
    print("\nInitializing RAG System (CLI Mode)")
    engine = ChatEngine(is_web_ui=False) 
    print("System Ready. (Type 'exit' to quit, 'clear' to reset memory)")
    
    while True:
        try:
            query = input("\nUser: ")
            if query.lower() in ["exit", "quit", "q"]:
                break
            if query.lower() == "clear":
                engine.clear_memory()
                print("Memory cleared.")
                continue

            print("AI: ", end="", flush=True)
            for chunk in engine.chat_stream(query):
                print(chunk, end="", flush=True)
            print() 

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"\nError: {e}")

def run_web_ui():
    print("\nLaunching Streamlit UI")
    try:
        subprocess.run(["streamlit", "run", "src/frontend/app.py"], check=True)
    except KeyboardInterrupt:
        print("\nStopped Web UI.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the RAG System")
    parser.add_argument("--web", action="store_true", help="Launch the Web UI")
    parser.add_argument("--test", action="store_true", help="Run diagnostic tests before starting")
    args = parser.parse_args()

    run_data_pipeline()

    if args.test:
        success = run_tests()
        if not success:
            sys.exit(1) 

    if args.web:
        run_web_ui()
    else:
        run_cli()