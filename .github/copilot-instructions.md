# AI Research Agent Development Guide

This is a sophisticated multi-tool AI agent built with LangChain, RAG, and MCP integration.

## Project Overview

- **Backend**: FastAPI server with RAG pipeline and agent reasoning
- **Frontend**: Streamlit interactive interface
- **RAG**: FAISS-based semantic retrieval (sub-150ms latency)
- **MCP Tools**: File reader, web search, code executor
- **Deployment**: Docker containerization

## Development Workflow

1. Modify source files in `/src`, `/backend`, or `/frontend`
2. Test locally with `python -m uvicorn backend.main:app --reload`
3. Run Streamlit with `streamlit run frontend/app.py`
4. Use Docker Compose for full stack: `docker-compose up`

## Key Files

- `backend/main.py` - FastAPI application
- `frontend/app.py` - Streamlit interface
- `src/rag/` - RAG pipeline and FAISS retriever
- `src/mcp/` - MCP tools and agent
- `requirements.txt` - Python dependencies

## Quick Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Start backend
python -m uvicorn backend.main:app --reload

# Start frontend
streamlit run frontend/app.py

# Run with Docker
docker-compose up --build

# Check API
curl http://localhost:8000/health
```

## Configuration

Copy `.env.example` to `.env` and update with your OpenAI API key:
```
OPENAI_API_KEY=sk-...
```

## API Documentation

Auto-generated docs available at `http://localhost:8000/docs` when backend is running.
