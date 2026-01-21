from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from src.config import Config
from src.model.loader import LLMLoader      
from src.prompts.manager import PromptManager 
from src.memory.manager import get_memory
from src.db.vectorstore import get_retriever

class ChatEngine:
    def __init__(self, session_id=None, is_web_ui=False):
        Config.initialize()
        if session_id is None:
            session_id = Config.Memory.DEFAULT_SESSION_ID
            
        self.is_web_ui = is_web_ui
        self.memory = get_memory(session_id=session_id)
        self.llm = LLMLoader().get_llm()
        self.retriever = get_retriever(top_k=Config.VectorDB.TOP_K)
        self.chain = self._build_chain()

    def _build_chain(self):
        prompt = PromptManager.get_rag_prompt_template(is_web_ui=self.is_web_ui)
        
        chain = (
            {
                "context": self.retriever, 
                "question": RunnablePassthrough(),
                "chat_history": lambda x: self.memory.get_formatted_history()
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
        return chain

    def chat_stream(self, user_query: str):
        full_response = ""
        for chunk in self.chain.stream(user_query):
            full_response += chunk
            yield chunk
            
        self.memory.add_user_message(user_query)
        self.memory.add_ai_message(full_response)

    def clear_memory(self):
        self.memory.clear()