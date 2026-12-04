import os
import hashlib
from pathlib import Path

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


# STEP 1: Load environment variables

BASE_DIR = Path(__file__).parent

load_dotenv(BASE_DIR / ".env")

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")


# STEP 2: Initialize LLM

model = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=groq_api_key,
    temperature=0.3
)


# STEP 3: Load embedding model

print("\nLoading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")


# STEP 4: Load user document

file_path = input(
    "\nEnter the path of your PDF or TXT file: "
).strip().strip('"')

file_path = Path(file_path)

if not file_path.is_file():
    raise FileNotFoundError("File not found. Please check the path.")

extension = file_path.suffix.lower()

if extension == ".txt":

    loader = TextLoader(
        str(file_path),
        encoding="utf-8"
    )

elif extension == ".pdf":

    loader = PyPDFLoader(str(file_path))

else:

    raise ValueError("Only PDF and TXT files are supported.")

docs = loader.load()

if not docs or not any(doc.page_content.strip() for doc in docs):
    raise ValueError("The uploaded document contains no readable text.")

print("\nDocument loaded successfully!")


# STEP 5: Split document into chunks

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(docs)

print("Total chunks created:", len(chunks))


# STEP 6: Create or load ChromaDB

file_hash = hashlib.sha256(
    file_path.read_bytes()
).hexdigest()

db_path = BASE_DIR / "chroma_db" / file_hash

if db_path.exists():

    vectorstore = Chroma(
        persist_directory=str(db_path),
        embedding_function=embeddings
    )

    print("Existing vector database loaded!")

else:

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(db_path)
    )

    print("New vector database created!")


# STEP 7: Create prompt template

template = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a helpful AI assistant.

        Answer the user's question using only the
        information provided in the context.

        If the answer is not available in the context,
        clearly say that you don't know based on
        the uploaded document."""
    ),
    (
        "human",
        "Context:\n{context}\n\nQuestion:\n{question}"
    )
])


# STEP 8: Ask questions

print("\nYour RAG application is ready!")
print("Type 'exit' to stop the application.")

while True:

    query = input("\nAsk your question: ")

    if query.lower() == "exit":
        print("Thank you for using the RAG application!")
        break

    # Retrieve relevant chunks

    retrieved_docs = vectorstore.similarity_search(
        query,
        k=3
    )

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    # Generate answer

    prompt = template.format_messages(
        context=context,
        question=query
    )

    result = model.invoke(prompt)

    print("\nAnswer:")
    print(result.content)
