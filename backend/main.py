"""
FastAPI backend for AI Research Agent.
Provides REST API endpoints for RAG queries and agent reasoning.
"""
from fastapi import FastAPI, HTTPException, File, UploadFile, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict
from typing import List, Optional, Dict, Any
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

load_dotenv()

from src.rag.retriever import FAISSRetriever
from src.rag.pipeline import RAGPipeline
from src.mcp.agent import MCPAgent
from src.utils.helpers import DocumentProcessor, ConfigManager, CacheManager
from src.utils.llm_provider import LLMFactory

app = FastAPI(
    title="AI Research Agent API",
    description="Multi-tool AI agent with RAG and MCP integration",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
config = ConfigManager.load_config()
retriever = FAISSRetriever()
rag_pipeline = None
cache = CacheManager()

# Get LLM provider from config/env
llm_provider = os.getenv("LLM_PROVIDER", "ollama")
agent = MCPAgent(llm_provider=llm_provider)

# Track initialization status
initialization_status = {"initialized": False, "error": None}


# Request/Response models
class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    use_rag: bool = True


class AgentRequest(BaseModel):
    query: str
    available_tools: Optional[List[str]] = None


class DocumentUploadRequest(BaseModel):
    documents: List[str]
    metadata: Optional[List[Dict[str, Any]]] = None


class IndexStats(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    total_documents: int
    embedding_dimension: int
    model_name: str


# Endpoints
@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "initialized": initialization_status["initialized"],
        "error": initialization_status["error"]
    }


@app.post("/initialize")
async def initialize(document_dir: Optional[str] = None):
    """
    Initialize RAG pipeline with documents.
    
    Args:
        document_dir: Directory containing documents (default: ./data)
    """
    global rag_pipeline, initialization_status
    
    try:
        doc_dir = document_dir or "./data"
        
        # Load documents
        documents = DocumentProcessor.load_documents(doc_dir)
        if not documents:
            raise ValueError(f"No documents found in {doc_dir}")
        
        # Extract content
        doc_contents = [doc["content"] for doc in documents]
        doc_metadata = [
            {
                "file_name": doc["file_name"],
                "file_path": doc["file_path"],
                "format": doc["format"]
            }
            for doc in documents
        ]
        
        # Build FAISS index
        build_time = retriever.build_index(doc_contents, doc_metadata)
        
        # Initialize RAG pipeline with configured LLM provider
        rag_pipeline = RAGPipeline(retriever, llm_provider=llm_provider)
        
        initialization_status["initialized"] = True
        initialization_status["error"] = None
        
        return {
            "success": True,
            "message": f"Initialized with {len(documents)} documents",
            "build_time_seconds": build_time,
            "documents_loaded": len(documents),
            "llm_provider": llm_provider
        }
    
    except Exception as e:
        initialization_status["error"] = str(e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query")
async def query(request: QueryRequest):
    """
    Query the research agent.
    
    Args:
        request: Query request with optional RAG usage
        
    Returns:
        Query result with answer and sources
    """
    if not initialization_status["initialized"]:
        raise HTTPException(status_code=400, detail="Agent not initialized. Call /initialize first.")
    
    if request.use_rag and rag_pipeline:
        result = rag_pipeline.query(request.query, top_k=request.top_k)
        return {
            "query": request.query,
            "answer": result["answer"],
            "sources": result["sources"][:2],  # Limit to 2 sources
            "retrieval_time_ms": result["retrieval_time_ms"],
            "scores": result["scores"]
        }
    else:
        # Direct LLM query without RAG
        llm = LLMFactory.create()
        response = llm.invoke(request.query)
        return {
            "query": request.query,
            "answer": response,
            "sources": [],
            "retrieval_time_ms": 0
        }


@app.post("/agent/reason")
async def agent_reason(request: AgentRequest):
    """
    Multi-step reasoning with MCP tools.
    
    Args:
        request: Agent reasoning request
        
    Returns:
        Reasoning trace and final answer
    """
    try:
        result = agent.reason(
            request.query,
            available_tools=request.available_tools or ["file_reader", "web_search", "code_executor"]
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/documents/upload")
async def upload_documents(request: DocumentUploadRequest):
    """
    Upload documents to RAG pipeline.
    
    Args:
        request: Documents to add
        
    Returns:
        Update status
    """
    if not initialization_status["initialized"]:
        raise HTTPException(status_code=400, detail="Agent not initialized. Call /initialize first.")
    
    try:
        retriever.add_documents(request.documents, request.metadata)
        global rag_pipeline
        if rag_pipeline:
            rag_pipeline.retriever = retriever
        
        return {
            "success": True,
            "documents_added": len(request.documents),
            "total_documents": len(retriever.documents)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_stats():
    """Get retriever statistics."""
    if not initialization_status["initialized"]:
        raise HTTPException(status_code=400, detail="Agent not initialized")
    
    return retriever.get_stats()


@app.get("/tools")
async def list_tools():
    """List available MCP tools."""
    return {"tools": agent.tool_registry.list_tools()}


@app.post("/retrieve")
async def retrieve_documents(query: str, top_k: int = 5):
    """
    Directly retrieve documents similar to query.
    
    Args:
        query: Query text
        top_k: Number of results
        
    Returns:
        Retrieved documents with scores
    """
    if not initialization_status["initialized"]:
        raise HTTPException(status_code=400, detail="Agent not initialized")
    
    try:
        docs, scores, retrieval_time = retriever.retrieve(query, top_k=top_k)
        return {
            "query": query,
            "documents": docs,
            "scores": scores,
            "retrieval_time_ms": retrieval_time,
            "count": len(docs)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/cache")
async def clear_cache():
    """Clear cache."""
    try:
        cache.clear()
        return {"success": True, "message": "Cache cleared"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
