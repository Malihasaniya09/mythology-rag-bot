import streamlit as st
import os

# Import your existing bot initialization function
from bot import initialize_bot

# --- Page Configuration ---
st.set_page_config(
    page_title="Mythology RAG Expert",
    page_icon="🏛️",
    layout="centered"
)

st.title("🏛️ Mythology Expert RAG Bot")
st.markdown("Ask me anything about Greek, Norse, or Indian mythology based on the provided texts!")

# --- Initialize the RAG Chain in Session State ---
# We use session state so the bot doesn't re-initialize on every keystroke
if "qa_chain" not in st.session_state:
    with st.spinner("Loading ancient texts and initializing vector database..."):
        st.session_state.qa_chain = initialize_bot()

# --- Initialize Chat History ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Display Chat History ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- User Input & Bot Response ---
if prompt := st.chat_input("Ask a question (e.g., 'Compare the afterlife in Norse and Greek myths')"):
    
    # 1. Add user message to history and display it
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Generate and display the bot's response
    with st.chat_message("assistant"):
        with st.spinner("Consulting the archives..."):
            # Call your Groq/LangChain pipeline
            result = st.session_state.qa_chain.invoke({"query": prompt})
            answer = result['result']
            
            # Format the mandatory citations
            sources = set()
            for doc in result["source_documents"]:
                source_file = os.path.basename(doc.metadata.get('source', 'Unknown'))
                sources.add(source_file)
            
            # Create a clean string for the sources
            source_text = "\n\n**Sources:**\n"
            for source in sources:
                source_text += f"- `{source}`\n"
            
            # Combine answer and sources
            full_response = answer + source_text
            
            # Display it in the UI
            st.markdown(full_response)
            
            # Save the bot's full response to history
            st.session_state.messages.append({"role": "assistant", "content": full_response})