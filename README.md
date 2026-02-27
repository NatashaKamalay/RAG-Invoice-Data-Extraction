# 📄 Invoice RAG System – Intelligent PDF Invoice Data Extraction

An AI-powered Retrieval-Augmented Generation (RAG) system that extracts structured invoice information from PDF documents using Google Gemini, LangChain, and FAISS vector database.
This project demonstrates real-world document intelligence using embeddings, semantic search, and large language models.

#  Project Overview
Invoices are semi-structured documents with varying layouts and formats. Traditional rule-based parsers fail when invoice formats change.
This project solves that problem using:

- PDF document loading
- Text chunking
- Embedding generation
- Vector similarity search
- Retrieval-Augmented Generation (RAG)
- LLM-based structured extraction

Instead of relying on fixed templates, this system understands the document context semantically.

#  System Architecture
High-Level Pipeline:
PDF  
→ Text Splitting  
→ Embedding Generation (Gemini)  
→ FAISS Vector Store  
→ Semantic Retrieval  
→ Prompt Engineering  
→ Gemini LLM  
→ Structured Invoice Extraction  

#  Tech Stack
- Python
- LangChain
- Google Gemini (gemini-2.5-flash)
- Gemini Embeddings (models/gemini-embedding-001)
- FAISS (Vector Store)
- PyPDFLoader
- dotenv

#  Project Structure
invoice-rag-langchain/

── app.py
── requirements.txt
── .gitignore
── README.md
── venv

#  Features
- Extracts structured invoice data from PDF
- Handles jumbled or poorly formatted text
- Uses semantic search instead of keyword search
- Built using a real RAG pipeline
- Secure API key handling via `.env`
- Clean modular function structure

#  Fields Extracted
The system extracts:
- Invoice Number
- Description
- Quantity
- Date
- Unit Price
- Amount
- Address

