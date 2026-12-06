import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import InMemoryVectorStore

# 1. Load environment variables (.env)
load_dotenv()

# 2. Cache LLM & Embeddings so they aren't recreated on every rerun
@st.cache_resource
def get_models():
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        timeout=30,
        max_retries=1,
    )
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2-preview",
        timeout=30,
        max_retries=1,
    )
    return llm, embeddings

llm, embeddings = get_models()

# 3. Session State Setup
if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# 4. RAG Indexing Function
def document_process(file_path):
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    if not chunks:
        raise ValueError("No readable text found in the uploaded PDF.")

    st.session_state.vector_db = InMemoryVectorStore.from_documents(
        documents=chunks, embedding=embeddings
    )

# 5. UI Header
st.subheader("Document QnA Chatbot - Ask Anything")

# 6. Screen 1: PDF Upload Screen
if not st.session_state.document_uploaded:
    file = st.file_uploader("Select your PDF file", type=["pdf"])
    if file:
        temp_path = "uploaded_document.pdf"
        with open(temp_path, "wb") as f:
            f.write(file.getbuffer())

        try:
            with st.spinner("Processing document..."):
                document_process(temp_path)
            st.session_state.document_uploaded = True
            st.rerun()
        except Exception as e:
            st.error(f"Failed to process PDF: {e}")

# 7. Screen 2: Chat Window
if st.session_state.document_uploaded and st.session_state.vector_db:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    query = st.chat_input("Ask anything about your PDF...")
    if query:
        with st.chat_message("user"):
            st.markdown(query)
        st.session_state.messages.append({"role": "user", "content": query})

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching document..."):
                    docs = st.session_state.vector_db.similarity_search(query, k=2)
                    context = "\n\n".join([doc.page_content for doc in docs])

                prompt = f"""You are a helpful assistant. Answer the user's question strictly based on the provided context. If the answer is not in the context, say you don't know.

Context:
{context}

Question: {query}"""

                # Stream tokens live instead of waiting for the full response
                response_text = st.write_stream(
                    chunk.content for chunk in llm.stream(prompt) if chunk.content
                )
                st.session_state.messages.append(
                    {"role": "assistant", "content": response_text}
                )
            except Exception as e:
                st.error(f"Error generating response: {e}")
