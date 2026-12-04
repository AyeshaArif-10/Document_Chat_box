
# 📚 RAG Document Chatbot

An AI-powered document question-answering application built using **Retrieval-Augmented Generation (RAG)**. This application allows users to upload their own PDF or TXT documents and interact with them through an AI-powered chatbot.

The application retrieves relevant information from uploaded documents and uses a Large Language Model (LLM) to generate context-based answers.

## 🚀 Features

- **Document Upload:** Upload PDF and TXT files directly through the application.
- **Document Processing:** Automatically loads and splits documents into smaller chunks.
- **Text Embeddings:** Converts document chunks into numerical vector representations using Hugging Face Embeddings.
- **Vector Database:** Stores document embeddings using ChromaDB.
- **Semantic Search:** Retrieves relevant document chunks based on the user's questions.
- **AI-Powered Responses:** Uses Groq LLM to generate answers based on retrieved document context.
- **Interactive Chatbot:** Provides a user-friendly interface using Streamlit.
- **Customizable Settings:** Adjust chunk size, chunk overlap, retrieval count (k), and temperature.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | RAG pipeline development |
| Streamlit | Interactive web application |
| Hugging Face | Text embedding generation |
| ChromaDB | Vector database |
| Groq API | Large Language Model |
| PyPDF | PDF document loading |

## 🧠 How RAG Works

The application follows a Retrieval-Augmented Generation pipeline.

### 1. Document Processing
- Users upload a PDF or TXT document.
- LangChain document loaders extract the text.
- RecursiveCharacterTextSplitter divides the text into smaller chunks.

### 2. Embedding Generation
- Hugging Face's `all-MiniLM-L6-v2` model converts text chunks into numerical embeddings.
- These embeddings capture the semantic meaning of the text.

### 3. Vector Storage
- ChromaDB stores the generated embeddings along with their corresponding text chunks.
- This enables efficient similarity-based retrieval.

### 4. Question Answering
- The user enters a question.
- The question is used to retrieve the most relevant document chunks.
- Retrieved context is passed to the Groq LLM.
- The LLM generates an answer based on the provided document context.

## 🔄 RAG Architecture

```text
             User Uploads Document
                      |
                      v
              Document Loader
                      |
                      v
                Text Splitter
                      |
                      v
             Embedding Generation
                      |
                      v
                 ChromaDB
                      |
                      |
              User Asks Question
                      |
                      v
                  Retriever
                      |
                      v
             Relevant Documents
                      |
                      v
                Groq LLM
                      |
                      v
                Final Answer
```

## 📂 Project Structure

```text
RAG/
│
├── app.py
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env
│
├── document loaders/
│   └── notes.txt
│
└── chroma_db/
```



## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/rag-document-chatbot.git
```

### Step 2: Navigate to the Project Directory

```bash
cd rag-document-chatbot
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**

```powershell
.venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

Alternatively, if you use uv:

```bash
uv pip install -r requirements.txt
```

### Step 5: Configure the API Key

Create a `.env` file in the project root directory.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```


## ▶️ Run the Application
## 📸 Application Screenshots

### 1. Application Interface
![Application Interface](screenshots/home.png)

### 2. Document Upload
![Document Upload](screenshots/uploaded_document.png)

### 3. Chat with Your Document
![Chat Interface](screenshots/output.png)

### Streamlit Web Application

Run the following command:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the application.

### Command-Line Application

You can also run the command-line version:

```bash
python main.py
```

Enter the path of your PDF or TXT document when prompted.

## 💬 How to Use

1. Open the Streamlit application.
2. Upload a PDF or TXT document.
3. Click on **Process Document**.
4. Wait for document processing and embedding generation.
5. Enter your question in the chat interface.
6. Receive an AI-generated answer based on your uploaded document.

## 📌 Future Improvements

- Support for additional document formats such as DOCX.
- Conversation memory and chat history.
- Multiple document uploads and combined retrieval.
- Improved retrieval techniques and reranking.
- Source citations showing where answers were found in documents.

## 🎯 Project Objective

The objective of this project is to understand and implement the concepts of Retrieval-Augmented Generation by integrating document processing, text embeddings, vector databases, semantic retrieval, and Large Language Models into a practical AI-powered application.

---

**Developed using Python, LangChain, ChromaDB, Hugging Face, Groq, and Streamlit.**

---

## 👩‍💻 Author

**Ayesha Arif**

B.Tech | Electronics and Communication Engineering

GitHub: [AyeshaArif-10](https://github.com/AyeshaArif-10)

Thank you for visiting my project!

**Best Regards,**  
**Ayesha Arif**
