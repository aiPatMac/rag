import json
from abc import ABC, abstractmethod
from typing import List, Dict, Any
from langchain_core.messages import HumanMessage, AIMessage
from src.config import Config

class BaseMemory(ABC):
    @abstractmethod
    def add_user_message(self, message: str): 
        pass

    @abstractmethod
    def add_ai_message(self, message: str): 
        pass

    @abstractmethod
    def get_history(self) -> List[Dict[str, str]]: 
        pass

    @abstractmethod
    def clear(self): 
        pass
    
    def get_formatted_history(self) -> List[Any]:
        formatted = []
        for msg in self.get_history():
            if msg["role"] == "user":
                formatted.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                formatted.append(AIMessage(content=msg["content"]))
        return formatted

class LocalMemory(BaseMemory):
    def __init__(self):
        self.history = []
        
    def add_user_message(self, message: str):
        self.history.append({"role": "user", "content": message})
        
    def add_ai_message(self, message: str):
        self.history.append({"role": "assistant", "content": message})
        
    def get_history(self) -> List[Dict[str, str]]:
        return self.history
        
    def clear(self):
        self.history = []

class RedisMemory(BaseMemory):
    def __init__(self, redis_url: str, session_id: str = "default_session"):
        import redis
        self.client = redis.from_url(redis_url)
        self.session_id = f"chat_history:{session_id}"
        print(f"Connected to Redis Memory (Session: {session_id})")

    def add_user_message(self, message: str):
        msg = json.dumps({"role": "user", "content": message})
        self.client.rpush(self.session_id, msg)

    def add_ai_message(self, message: str):
        msg = json.dumps({"role": "assistant", "content": message})
        self.client.rpush(self.session_id, msg)

    def get_history(self) -> List[Dict[str, str]]:
        items = self.client.lrange(self.session_id, 0, -1)
        return [json.loads(item) for item in items]

    def clear(self):
        self.client.delete(self.session_id)

def get_memory(session_id: str = "user_1") -> BaseMemory:
    mem_config = Config.Memory
    active_type = mem_config.ACTIVE_TYPE
    
    if active_type == "remote":
        if not mem_config.REDIS_URL:
            print("Warning: ACTIVE_MEMORY_TYPE is 'remote' but REDIS_URL is missing. Falling back to local.")
            return LocalMemory()
        try:
            return RedisMemory(mem_config.REDIS_URL, session_id)
        except Exception as e:
            print(f"Redis connection failed ({e}). Falling back to Local Memory.")
            return LocalMemory()
                        
    return LocalMemory()