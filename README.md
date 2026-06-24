# YouTube RAG Chatbot

A Retrieval Augmented Generation (RAG) chatbot that answers questions from any YouTube video using its transcript.

## Features

- Extracts YouTube video transcripts
- Splits transcript into chunks
- Creates embeddings using Hugging Face
- Stores embeddings in FAISS Vector Store
- Retrieves relevant transcript chunks using semantic search
- Generates answers using Groq Llama 3.3 70B
- Streamlit UI

## Tech Stack

- Python
- LangChain
- Hugging Face Embeddings
- FAISS
- Groq
- Streamlit

## Workflow

YouTube URL
→ Transcript Extraction
→ Text Splitting
→ Embeddings
→ FAISS Vector Store
→ Retriever
→ Prompt Template
→ Groq LLM
→ Answer Generation

## Installation

```bash
pip install -r requirements.txt
streamlit run YtChatBot.py