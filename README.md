# DocuSense AI — Context-Grounded PDF RAG Application

An end-to-end Retrieval-Augmented Generation (RAG) web application enabling context-grounded Q&A over multi-page PDF documents with strict hallucination guardrails.

## Features
- **Context-Grounded Q&A:** Answers questions strictly from uploaded PDF content, preventing hallucinations on out-of-scope queries.
- **Document Ingestion Pipeline:** Parses multi-page PDFs with `PyPDFLoader` and splits text using `RecursiveCharacterTextSplitter` (1,000-character chunks with 200-character overlap).
- **Vector Similarity Search:** Generates embeddings via `gemini-embedding-2-preview` and performs semantic retrieval using `InMemoryVectorStore`.
- **Stateful UI:** Built with Streamlit (`st.session_state`) for reliable session persistence and error handling on malformed or empty inputs.

## Tech Stack
- **Frontend:** Streamlit
- **LLM & Embeddings:** Google Gemini REST API (`gemini-2.5-flash`, `gemini-embedding-2-preview`)
- **Framework:** LangChain (`PyPDFLoader`, `RecursiveCharacterTextSplitter`, `InMemoryVectorStore`)
- **Language:** Python 3.10+

## Setup & Run Locally

1. **Clone the repository**
   ```bash
   git clone [https://github.com/achal-hahah/docusense-pdf-rag.git](https://github.com/achal-hahah/docusense-pdf-rag.git)
   cd docusense-pdf-rag

   Install dependencies

Bash
pip install -r requirements.txt
Set your API key
Create a .env file in the root folder and add:

Code snippet
GOOGLE_API_KEY="your_google_gemini_api_key"
Launch the app

Bash
streamlit run app.py
