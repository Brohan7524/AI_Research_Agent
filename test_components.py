"""
Basic tests for AI Research Agent components.
Run with: pytest test_components.py
"""
import pytest
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from src.rag.retriever import FAISSRetriever
from src.mcp.tools import FileReaderTool, WebSearchTool, CodeExecutorTool, ToolRegistry
from src.utils.helpers import DocumentProcessor, ConfigManager, CacheManager


class TestFAISSRetriever:
    """Test FAISS retriever functionality."""
    
    def test_initialization(self):
        """Test retriever initialization."""
        retriever = FAISSRetriever()
        assert retriever.embedding_dim == 384
        assert retriever.documents == []
    
    def test_build_index(self):
        """Test index building."""
        retriever = FAISSRetriever()
        docs = [
            "Machine learning is a subset of artificial intelligence.",
            "Python is a popular programming language.",
            "Deep learning uses neural networks."
        ]
        build_time = retriever.build_index(docs)
        assert build_time > 0
        assert len(retriever.documents) == 3
    
    def test_retrieve(self):
        """Test document retrieval."""
        retriever = FAISSRetriever()
        docs = [
            "Machine learning is a subset of artificial intelligence.",
            "Python is a popular programming language.",
            "Deep learning uses neural networks."
        ]
        retriever.build_index(docs)
        results, scores, retrieval_time = retriever.retrieve("machine learning", top_k=2)
        assert len(results) == 2
        assert retrieval_time < 200  # Should be under 200ms


class TestMCPTools:
    """Test MCP tool implementations."""
    
    def test_file_reader_tool(self):
        """Test file reader tool."""
        result = FileReaderTool.list_files(".")
        assert result["success"]
        assert "files" in result
    
    def test_code_executor_python(self):
        """Test Python code execution."""
        result = CodeExecutorTool.execute_python("print('test')")
        assert result["success"]
        assert "test" in result["stdout"]
    
    def test_tool_registry(self):
        """Test tool registry."""
        registry = ToolRegistry()
        tools = registry.list_tools()
        assert len(tools) == 3
        tool_names = [t["name"] for t in tools]
        assert "file_reader" in tool_names
        assert "web_search" in tool_names
        assert "code_executor" in tool_names


class TestDocumentProcessor:
    """Test document processing utilities."""
    
    def test_chunk_document(self):
        """Test document chunking."""
        text = " ".join(["word"] * 1000)
        chunks = DocumentProcessor.chunk_document(text, chunk_size=100, overlap=10)
        assert len(chunks) > 0
        assert len(chunks[0].split()) <= 100


class TestCacheManager:
    """Test cache management."""
    
    def test_cache_operations(self):
        """Test cache set/get operations."""
        cache = CacheManager(cache_dir=".test_cache")
        
        # Set value
        cache.set("test_key", {"data": "test_value"})
        
        # Get value
        value = cache.get("test_key")
        assert value is not None
        assert value["data"] == "test_value"
        
        # Clear cache
        cache.clear()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
