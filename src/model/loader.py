import os
from langchain_ollama import OllamaLLM
from langchain_openai import ChatOpenAI
from src.config import Config

class LLMLoader:
    def __init__(self):
        self.model_cfg = Config.Models

    def get_llm(self):
        active_type = self.model_cfg.ACTIVE_MODEL_TYPE
        temperature = self.model_cfg.LLM_TEMPERATURE

        if active_type == "local":
            model_name = self.model_cfg.LOCAL_MODEL_NAME
            print(f"Loading Local Model ({self.model_cfg.LOCAL_PROVIDER}): {model_name}")
            
            return OllamaLLM(
                model=model_name,
                temperature=temperature
            )

        elif active_type == "remote":
            provider = self.model_cfg.REMOTE_PROVIDER
            model_name = self.model_cfg.REMOTE_MODEL_NAME
            
            print(f"Loading Remote Model ({provider}): {model_name}")

            if provider == "openai":
                if not self.model_cfg.OPENAI_API_KEY:
                    raise ValueError("Error: Active model is 'remote' (openai) but OPENAI_API_KEY is missing.")
                
                return ChatOpenAI(
                    model=model_name,
                    temperature=temperature,
                    api_key=self.model_cfg.OPENAI_API_KEY
                )
            
            else:
                raise ValueError(f"Error: Unsupported remote provider '{provider}'")

        else:
            raise ValueError(f"Error: Invalid ACTIVE_MODEL_TYPE '{active_type}'. Must be 'local' or 'remote'.")