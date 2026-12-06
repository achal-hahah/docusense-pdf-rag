import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import InMemoryVectorStore

load_dotenv()

@st.cache_resource
def get_models():
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        max_retries=1,
    )
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2-preview",
        output_dimensionality=768,
    )
    return llm, embeddings

llm, embeddings = get_models()

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None
if "first_chunk" not in st.session_state:
    st.session_state.first_chunk = ""
if "messages" not in st.session_state:
    st.session_state.messages = []

def document_process(file_path):
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    if not chunks:
        raise ValueError("No readable text found in the uploaded PDF.")

    # Save the first chunk (document header/title/name) so it's always available
    st.session_state.first_chunk = chunks[0].page_content
    st.session_state.vector_db = InMemoryVectorStore.from_documents(
        documents=chunks, embedding=embeddings
    )

st.subheader("Document QnA Chatbot - Ask Anything")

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
                    docs = st.session_state.vector_db.similarity_search(query, k=4)
                    retrieved_texts = [st.session_state.first_chunk] + [
                        doc.page_content for doc in docs
                        if doc.page_content != st.session_state.first_chunk
                    ]
                    context = "\n\n".join(retrieved_texts)

                prompt = f"""You are a helpful assistant. Answer the user's question strictly based on the provided context. If the answer is not in the context, say you don't know.

Context:
{context}

Question: {query}"""

                def stream_text():
                    for chunk in llm.stream(prompt):
                        if isinstance(chunk.content, str):
                            yield chunk.content
                        elif isinstance(chunk.content, list):
                            for block in chunk.content:
                                if isinstance(block, dict) and block.get("type") == "text":
                                    yield block.get("text", "")

                response_text = st.write_stream(stream_text())
                with st.expander("View Retrieved Context"):
                    st.text(context)

                st.session_state.messages.append(
                    {"role": "assistant", "content": response_text}
                )
            except Exception as e:
                st.error(f"Error generating response: {e}")
