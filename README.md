# AI Educational Tutor (RAG)

A portfolio-ready tutor that answers questions from your own course materials. It extracts PDF, TXT, and Markdown text, splits it into overlapping chunks, retrieves the most relevant passages with embeddings, and asks a local language model to explain the answer with source citations.

## Features

- Upload multiple PDF, TXT, or Markdown documents
- Local semantic search using Ollama embeddings and cosine similarity
- Beginner-friendly answers grounded in retrieved course passages
- Inline source citations and an expandable view of retrieved passages
- Session-only document storage; no cloud API key required

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com/) installed and running
- Models downloaded in Ollama:

```powershell
ollama pull nomic-embed-text
ollama pull llama3.2
```

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. Upload course material, select **Build / refresh knowledge base**, then ask a question in the chat box. The default Ollama URL is `http://localhost:11434`; model names and retrieval count can be changed in the sidebar.

## Run tests

```powershell
pip install pytest
pytest
```

The tests cover chunking and overlap, invalid chunk settings, cosine similarity, and retrieval ranking. The app requires Ollama for end-to-end embedding and answer generation.
