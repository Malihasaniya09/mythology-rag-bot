🏛️ Mythology Expert RAG Bot
1. Project Overview
This project is a Retrieval-Augmented Generation (RAG) pipeline designed to act as a Mythology Expert. It ingests a custom knowledge base of classical mythological texts—Greek, Norse, and Indian—processes them into a local vector database, and uses a Large Language Model to provide highly grounded, accurate answers complete with explicit source citations.

2. Tech Stack

Language: Python 3.11+ 


Framework: LangChain (Core, Classic, and HuggingFace) 


LLM Provider: Groq API using the llama-3.1-8b-instant model 


Embeddings: HuggingFace (sentence-transformers/all-MiniLM-L6-v2) 


Vector Database: FAISS (faiss-cpu) 


Frontend: Streamlit 


Document Loaders: pypdf, unstructured, and python-docx 

3. Architecture Overview
The pipeline follows a strict modular structure to separate indexing from retrieval:


Ingestion & Indexing (ingest.py): Documents are loaded from a /data directory, split into semantic chunks, converted into vector embeddings, and persisted to a local FAISS index.


Retrieval & Generation (app.py / bot.py): User queries are matched against the index using Maximum Marginal Relevance (MMR) to ensure diverse context retrieval. The context is then passed to a Llama 3.1 model with a strict system prompt to prevent hallucinations.

4. Chunking Strategy

Strategy: RecursiveCharacterTextSplitter 


Why: This strategy was chosen because it respects the structural boundaries of the text (paragraphs and sentences) rather than splitting at arbitrary character counts. This is essential for preserving the narrative flow of mythological stories, ensuring that the AI receives complete concepts for better grounding.

5. Embedding Model and Vector Database

Embedding Model: sentence-transformers/all-MiniLM-L6-v2 


Why: This provides high-quality semantic vectors while running locally on the CPU, removing the need for external API calls during the ingestion phase.


Vector Database: FAISS (Facebook AI Similarity Search) 


Why: FAISS is a lightweight, high-performance library for similarity search that allows for local disk persistence, meeting the requirement that the database should not need to be rebuilt every time the bot runs.

6. Setup Instructions
    1. Clone the Repository:
    git clone https://github.com/Malihasaniya09/mythology-rag-bot.git
    cd mythology-rag-bot
    2. Create and Activate Virtual Environment:
    python -m venv venv_rag
    # Windows:
     venv_rag\Scripts\activate
    # Mac/Linux:
      source venv_rag/bin/activate
    3. Install Dependencies:
      pip install -r requirements.txt
    4. Set Environment Variables:
      Create a .env file in the root directory (see Section 7).
    5. Build the Vector Database:
        Ensure your mythology documents are inside the /data folder, then run the indexing script:
        python ingest.py
    6. Launch the Application:
       Start the Streamlit web interface:
         streamlit run app.py
        (Alternatively, run the CLI version via python bot.py)
    7. Environment Variables
       This project requires a .env file in the root directory to store API keys securely. Never commit this file to version control.
       GROQ_API_KEY=your_actual_groq_api_key_here
       (You can obtain a free API key by creating an account at console.groq.com)
    8.  Example Queries
     Try asking the bot these questions to see how it performs:

     "Who is holding Odysseus captive, and which god is raging against him?" * Expected Theme: The bot will extract details specifically from the Greek texts (The Odyssey).

     "In the Norse traditions, how were the first humans created?" * Expected Theme: The bot will explain the story of the trees (Ask and Embla) using the Norse text (The Prose Edda).

     "Compare how the realm of the dead or the afterlife is described in the Norse myths versus the Greek myths." * Expected Theme: The bot will successfully synthesize information across multiple documents, comparing the plains of Ida to the house of Hades.

     "Who is Valmiki or Dasaratha?"

     Expected Theme: The bot will pull context strictly from the Indian text (The Ramayana).

     "What were the primary economic trade policies between the Mayan empire and the Aztecs during the 15th century?" * Expected Theme: The bot will explicitly refuse to answer and state it does not know, proving the anti-hallucination guardrails work perfectly.

7. Known Limitations
Translation & Phonetic Variations: The bot relies on semantic matching. If a user queries "Rama" but the 19th-century public domain text spells it "Ráma" or "Daśaratha", the vector search may occasionally struggle to find the exact match due to these archaic phonetic spellings.

Vector Greediness: Highly detailed, massive texts (like the complete Odyssey) can dominate similarity scores. While Maximum Marginal Relevance (MMR) is implemented to force diversity, queries with heavy Greek phrasing might still occasionally crowd out smaller texts in the context window.

Text-Only Processing: The current PyPDF and unstructured loaders extract plain text. Any maps, illustrations, or complex tables present in the original PDFs or DOCX files are ignored by the embedding model.