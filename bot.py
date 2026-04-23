import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

load_dotenv()

def initialize_bot():
    # 1. Embeddings (Updated to the new package to remove warnings)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.load_local("mythology_db", embeddings, allow_dangerous_deserialization=True)
    
    # 2. LLM setup
    llm = ChatGroq(
        model_name="llama-3.1-8b-instant", 
        temperature=0
    )

    # 3. STRICT Custom Prompt to prevent hallucinations
    prompt_template = """Use the following pieces of context to answer the question at the end. 
    If the answer is not contained in the provided context, you must explicitly state that you do not know. 
    Do NOT use your own external knowledge or training data to answer.

    Context:
    {context}

    Question: {question}
    Answer explicitly based ONLY on the provided context:"""
    
    PROMPT = PromptTemplate(
        template=prompt_template, input_variables=["context", "question"]
    )
    
    # 4. Setup Retrieval Chain with MMR for better source diversity
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        # Use MMR to force diversity across different documents
        retriever=vector_store.as_retriever(
            search_type="mmr", 
            search_kwargs={"k": 8, "fetch_k": 30}
        ),
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT} 
    )
    return qa_chain

def chat_loop():
    bot = initialize_bot()
    print("\n--- Mythology Expert Bot (Type 'exit' to quit) ---")
    
    while True:
        query = input("\nYou: ")
        if query.lower() in ['exit', 'quit']: break

        result = bot.invoke({"query": query})
        print(f"\nBot: {result['result']}")
        
        print("\nSOURCES:")
        # Deduplicate sources so it looks cleaner in the terminal
        sources = set()
        for doc in result["source_documents"]:
            source_file = os.path.basename(doc.metadata.get('source', 'Unknown'))
            sources.add(source_file)
            
        for source in sources:
            print(f"- {source}")

if __name__ == "__main__":
    chat_loop()