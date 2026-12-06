import streamlit as st
from time import sleep
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import InMemoryVectorStore

# 1. Load environment variables (.env)
load_dotenv()

# 2. Initialize LLM
llm = ChatGoogleGenerativeAI(model="gemini-flash-latest")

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

    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")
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

        with st.spinner("Processing document..."):
            document_process(temp_path)

        st.markdown("Document processed successfully!")
        st.session_state.document_uploaded = True
        sleep(2)
        st.rerun()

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

        # Similarity Search (Top 2 matching chunks)
        docs = st.session_state.vector_db.similarity_search(query, k=2)
        context = "\n\n".join([doc.page_content for doc in docs])

        prompt = f"""You are a helpful assistant. Answer the user's question strictly based on the provided context. If the answer is not in the context, say you don't know.

Context:
{context}

Question: {query}"""

        result = llm.invoke(prompt)

        with st.chat_message("assistant"):
            st.markdown(result.content)
        st.session_state.messages.append({"role": "assistant", "content": result.content})
