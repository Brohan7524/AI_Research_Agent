"""
Utility functions for document processing and configuration.
"""
import os
import json
from typing import List, Dict, Any
from pathlib import Path
import yaml


class DocumentProcessor:
    """Process various document formats."""
    
    SUPPORTED_FORMATS = {'.txt', '.md', '.pdf', '.json', '.csv'}
    
    @staticmethod
    def load_documents(directory: str) -> List[Dict[str, Any]]:
        """
        Load documents from directory.
        
        Args:
            directory: Directory path
            
        Returns:
            List of documents with content and metadata
        """
        documents = []
        path = Path(directory)
        
        for file_path in path.rglob('*'):
            if file_path.suffix.lower() in DocumentProcessor.SUPPORTED_FORMATS:
                try:
                    content = file_path.read_text(encoding='utf-8')
                    documents.append({
                        "file_path": str(file_path),
                        "file_name": file_path.name,
                        "content": content,
                        "format": file_path.suffix.lower()
                    })
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
        
        return documents
    
    @staticmethod
    def chunk_document(content: str, chunk_size: int = 512, overlap: int = 50) -> List[str]:
        """
        Split document into overlapping chunks.
        
        Args:
            content: Document content
            chunk_size: Size of each chunk
            overlap: Overlap between chunks
            
        Returns:
            List of chunks
        """
        chunks = []
        words = content.split()
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk = ' '.join(words[i:i + chunk_size])
            if chunk.strip():
                chunks.append(chunk)
        
        return chunks


class ConfigManager:
    """Manage configuration from files and environment variables."""
    
    @staticmethod
    def load_config(config_path: str = ".env.yaml") -> Dict[str, Any]:
        """
        Load configuration from YAML file.
        
        Args:
            config_path: Path to config file
            
        Returns:
            Configuration dictionary
        """
        config = {}
        
        # Load from YAML if exists
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f) or {}
        
        # Override with environment variables
        for key, value in os.environ.items():
            if key.startswith('RAG_') or key.startswith('MCP_'):
                config[key.lower()] = value
        
        return config
    
    @staticmethod
    def save_config(config: Dict[str, Any], config_path: str = ".env.yaml"):
        """
        Save configuration to YAML file.
        
        Args:
            config: Configuration dictionary
            config_path: Path to save config
        """
        with open(config_path, 'w') as f:
            yaml.dump(config, f)


class CacheManager:
    """Simple cache management for retriever results."""
    
    def __init__(self, cache_dir: str = ".cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
    
    def get(self, key: str) -> Any:
        """Get value from cache."""
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            try:
                with open(cache_file, 'r') as f:
                    return json.load(f)
            except:
                return None
        return None
    
    def set(self, key: str, value: Any):
        """Set value in cache."""
        cache_file = self.cache_dir / f"{key}.json"
        try:
            with open(cache_file, 'w') as f:
                json.dump(value, f)
        except:
            pass
    
    def clear(self):
        """Clear all cache."""
        import shutil
        shutil.rmtree(self.cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
