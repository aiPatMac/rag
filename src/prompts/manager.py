from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from src.config import Config

class PromptManager:
    @staticmethod
    def get_rag_prompt_template(is_web_ui: bool = False):
        description = Config.Prompts.WEBSITE_DESCRIPTION
        language = Config.Prompts.RESPONSE_LANGUAGE    

        format_instruction = ""
        if is_web_ui:
            format_instruction = "Always answer using clean, well-structured Markdown formatting (headers, bolding, lists, etc.)."

        system_message = f"""You are a helpful assistant for a webpage about specific topics.
        
        Website Context:
        {description}
        
        Use the following pieces of retrieved context to answer the question.
        If you don't know the answer, just say that you don't know.
        
        Context:
        {{context}}
        
        Answer in language: 
        {language}
        {format_instruction}
        """
        
        template = ChatPromptTemplate.from_messages([
            ("system", system_message),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ])
        
        return template