import sys
import os
import streamlit as st

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(current_dir))
if root_dir not in sys.path:
    sys.path.append(root_dir)

from src.rag.engine import ChatEngine

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")

def main():
    st.title("🤖 Local RAG Assistant")
    
    if "engine" not in st.session_state:
        with st.spinner("Initializing System..."):
            st.session_state.engine = ChatEngine(is_web_ui=True)
        st.success("System Ready!")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.header("Controls")
        if st.button("Clear Memory 🗑️"):
            st.session_state.engine.clear_memory()
            st.session_state.messages = []
            st.rerun()
        st.markdown("---")
        st.markdown("**Status:** System Online")
        st.markdown(f"**Model:** {st.session_state.engine.model_cfg.LLM_MODEL}")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question based on the documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            try:
                for chunk in st.session_state.engine.chat_stream(prompt):
                    full_response += chunk
                    response_placeholder.markdown(full_response + "▌")
                response_placeholder.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            except Exception as e:
                st.error(f"Error generating response: {e}")

if __name__ == "__main__":
    main()