# RAG Search Application

A Retrieval-Augmented Generation (RAG) application that allows users to search PDF documents and generate AI-powered answers using semantic search.

## Features

- PDF document loading
- Text chunking
- Embedding generation
- FAISS vector store
- Semantic similarity search
- Groq LLM integration
- AI-generated responses

## Tech Stack

- Python
- LangChain
- FAISS
- Sentence Transformers
- Groq API

## Project Structure

```
RAG/
│
├── data/
├── notebook/
├── src/
├── app.py
├── requirement.txt
├── README.md
└── .gitignore
```

## Installation

```bash
pip install -r requirement.txt
```
## ⚙️ Architecture

PDF Documents
      │
      ▼
Data Loader
      │
      ▼
Text Chunking
      │
      ▼
Embeddings
      │
      ▼
FAISS Vector Store
      │
      ▼
Similarity Search
      │
      ▼
Groq LLM
      │
      ▼
Generated Answer

## Run

```bash
python app.py
```

## Future Improvements

- Streamlit interface
- Chat history
- Multiple PDF support
- Hybrid search