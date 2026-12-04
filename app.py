'''import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ---------- Page config ----------
st.set_page_config(page_title="RAG Chatbot", page_icon="📄", layout="wide")

BASE_DIR = Path(__file__).parent
FILE_PATH = BASE_DIR / "document loaders" / "notes.txt"
DB_PATH = BASE_DIR / "chroma_db"


# ---------- Environment ----------
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    st.error("GROQ_API_KEY not found in .env file")
    st.stop()


# ---------- Cached resources (loaded once, not on every rerun) ----------
@st.cache_resource(show_spinner="Loading embeddings model...")
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


@st.cache_resource(show_spinner="Preparing vector database...")
def load_vectorstore(chunk_size: int, chunk_overlap: int):
    embeddings = load_embeddings()

    # Reuse existing DB if present
    if DB_PATH.exists() and any(DB_PATH.iterdir()):
        return Chroma(persist_directory=str(DB_PATH), embedding_function=embeddings)

    if not FILE_PATH.exists():
        st.error(f"Document not found: {FILE_PATH}")
        st.stop()

    docs = TextLoader(str(FILE_PATH), encoding="utf-8").load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(DB_PATH),
    )


@st.cache_resource
def load_model(temperature: float):
    return ChatGroq(
        model="openai/gpt-oss-120b",
        api_key=groq_api_key,
        temperature=temperature,
    )


template = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a helpful AI assistant.
        Answer the question using only the provided context.
        If the answer is not available in the context,
        say that you don't know based on the given document.""",
    ),
    ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
])


# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    k = st.slider("Chunks to retrieve (k)", 1, 10, 3)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.1)
    chunk_size = st.number_input("Chunk size (first build only)", 100, 2000, 500, 50)
    chunk_overlap = st.number_input("Chunk overlap (first build only)", 0, 500, 50, 10)

    st.caption(
        "Chunk settings only apply when the ChromaDB is created. "
        "Delete the `chroma_db` folder to rebuild with new values."
    )

    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown(f"**Document:** `{FILE_PATH.name}`")


# ---------- Load resources ----------
vectorstore = load_vectorstore(int(chunk_size), int(chunk_overlap))
model = load_model(temperature)


# ---------- Main UI ----------
st.title("📄 Chat with your Document")
st.caption("Ask questions about your notes. Answers come only from the document.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Show chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 Retrieved chunks"):
                for i, src in enumerate(msg["sources"], start=1):
                    st.markdown(f"**Chunk {i}**")
                    st.text(src)

# Chat input
query = st.chat_input("Ask your question...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            retrieved_docs = vectorstore.similarity_search(query, k=k)
            context = "\n\n".join(doc.page_content for doc in retrieved_docs)

            prompt = template.format_messages(context=context, question=query)

            try:
                result = model.invoke(prompt)
                answer = result.content
            except Exception as e:
                answer = f"Error while generating answer: {e}"

        st.markdown(answer)

        sources = [doc.page_content for doc in retrieved_docs]
        with st.expander("📚 Retrieved chunks"):
            for i, src in enumerate(sources, start=1):
                st.markdown(f"**Chunk {i}**")
                st.text(src)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )'''





import os
import hashlib
import tempfile
from pathlib import Path

import streamlit as st

from dotenv import load_dotenv

from langchain_groq import ChatGroq

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader
)

from langchain_core.prompts import ChatPromptTemplate

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_chroma import Chroma


# ==========================================
# STEP 1: PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Chat with your Document",
    page_icon="📄",
    layout="wide"
)


# ==========================================
# STEP 2: LOAD API KEY
# ==========================================

BASE_DIR = Path(__file__).parent

load_dotenv(BASE_DIR / ".env")

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    st.error("GROQ_API_KEY not found in .env file.")
    st.stop()


# ==========================================
# STEP 3: LOAD EMBEDDING MODEL
# ==========================================

@st.cache_resource
def load_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# ==========================================
# STEP 4: LOAD GROQ MODEL
# ==========================================

@st.cache_resource
def load_llm(temperature):

    return ChatGroq(
        model="openai/gpt-oss-120b",
        api_key=groq_api_key,
        temperature=temperature
    )


# ==========================================
# STEP 5: PROCESS UPLOADED DOCUMENT
# ==========================================

@st.cache_resource(show_spinner=False)
def process_document(file_bytes, file_name, chunk_size, chunk_overlap):

    # Generate unique database ID

    file_hash = hashlib.sha256(file_bytes).hexdigest()

    db_id = hashlib.sha256(
        f"{file_hash}_{chunk_size}_{chunk_overlap}".encode()
    ).hexdigest()

    db_path = BASE_DIR / "chroma_db" / db_id

    # Create temporary file

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_file = Path(temp_dir) / file_name

        temp_file.write_bytes(file_bytes)

        # Load PDF or TXT

        if temp_file.suffix.lower() == ".pdf":

            loader = PyPDFLoader(str(temp_file))

        elif temp_file.suffix.lower() == ".txt":

            loader = TextLoader(
                str(temp_file),
                encoding="utf-8"
            )

        else:

            raise ValueError("Only PDF and TXT files are supported.")

        docs = loader.load()

    if not docs or not any(doc.page_content.strip() for doc in docs):
        raise ValueError(
            "The uploaded document contains no readable text."
        )

    # Split documents into chunks

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = text_splitter.split_documents(docs)

    if not chunks:
        raise ValueError("No chunks were created.")

    # Load embeddings

    embeddings = load_embeddings()

    # Create or load ChromaDB

    if db_path.exists() and any(db_path.iterdir()):

        vectorstore = Chroma(
            persist_directory=str(db_path),
            embedding_function=embeddings
        )

    else:

        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=str(db_path)
        )

    return vectorstore, len(chunks), db_id


# ==========================================
# STEP 6: SIDEBAR SETTINGS
# ==========================================

st.sidebar.title("⚙️ Settings")

k = st.sidebar.slider(
    "Chunks to retrieve (k)",
    min_value=1,
    max_value=10,
    value=3
)

temperature = st.sidebar.slider(
    "Temperature",
    min_value=0.0,
    max_value=1.0,
    value=0.3,
    step=0.1
)

chunk_size = st.sidebar.number_input(
    "Chunk size (first build only)",
    min_value=200,
    max_value=2000,
    value=500,
    step=100
)

chunk_overlap = st.sidebar.number_input(
    "Chunk overlap (first build only)",
    min_value=0,
    max_value=500,
    value=50,
    step=10
)

st.sidebar.caption(
    "Chunk settings apply when a new ChromaDB is created."
)

if st.sidebar.button("🗑️ Clear chat"):

    st.session_state.messages = []

    st.rerun()


# ==========================================
# STEP 7: MAIN APPLICATION UI
# ==========================================

st.title("📄 Chat with your Document")

st.write(
    "Upload your PDF or TXT document and ask questions. "
    "Answers come only from your uploaded document."
)

st.divider()


# ==========================================
# STEP 8: DOCUMENT UPLOADER
# ==========================================

st.subheader("📁 Upload Your Document")

uploaded_file = st.file_uploader(
    "Choose a PDF or TXT file",
    type=["pdf", "txt"],
    help="Upload the document you want to chat with."
)


# ==========================================
# STEP 9: PROCESS DOCUMENT BUTTON
# ==========================================

if uploaded_file is not None:

    st.success(f"Selected file: {uploaded_file.name}")

    if st.button("🚀 Process Document", type="primary"):

        try:

            file_bytes = uploaded_file.getvalue()

            with st.spinner(
                "Processing document... Please wait."
            ):

                vectorstore, total_chunks, db_id = process_document(
                    file_bytes,
                    uploaded_file.name,
                    int(chunk_size),
                    int(chunk_overlap)
                )

                st.session_state.vectorstore = vectorstore

                st.session_state.file_name = uploaded_file.name

                st.session_state.active_db_id = db_id

                st.session_state.messages = []

            st.success("Document processed successfully!")

            st.info(f"Total chunks created: {total_chunks}")

        except Exception as e:

            st.error(f"Error processing document: {str(e)}")


st.divider()


# ==========================================
# STEP 10: CHAT SECTION
# ==========================================

st.subheader("💬 Ask Questions About Your Document")

if "messages" not in st.session_state:

    st.session_state.messages = []


if "vectorstore" in st.session_state:

    st.caption(
        f"Currently chatting with: {st.session_state.file_name}"
    )

    # Display previous messages

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])


    # User question input

    query = st.chat_input("Ask your question...")

    if query:

        # Display user question

        st.session_state.messages.append({
            "role": "user",
            "content": query
        })

        with st.chat_message("user"):

            st.markdown(query)


        # Generate AI response

        with st.chat_message("assistant"):

            with st.spinner("Searching your document..."):

                try:

                    vectorstore = st.session_state.vectorstore

                    # Retrieve relevant chunks

                    retrieved_docs = vectorstore.similarity_search(
                        query,
                        k=k
                    )

                    context = "\n\n".join(
                        doc.page_content
                        for doc in retrieved_docs
                    )

                    # Create prompt template

                    template = ChatPromptTemplate.from_messages([
                        (
                            "system",
                            """You are a helpful AI assistant.

                            Answer the user's question using only
                            the information provided in the context.

                            If the answer is not available in the
                            context, say that you don't know based
                            on the uploaded document."""
                        ),
                        (
                            "human",
                            "Context:\n{context}\n\nQuestion:\n{question}"
                        )
                    ])

                    prompt = template.format_messages(
                        context=context,
                        question=query
                    )

                    # Call Groq LLM

                    model = load_llm(temperature)

                    result = model.invoke(prompt)

                    answer = result.content

                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:

                    st.error(f"Error: {str(e)}")

else:

    st.info(
        "👆 Upload a PDF or TXT document and click "
        "'Process Document' to start chatting."
    )