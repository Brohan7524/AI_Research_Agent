"""
FAISS-based semantic retriever for RAG pipeline.
Provides sub-150ms latency on corpora up to 300 documents.
"""
import time
import os
import shutil
from typing import List, Tuple, Optional
from urllib.parse import unquote, urlparse
import numpy as np
import huggingface_hub

if not hasattr(huggingface_hub, "cached_download"):
    from huggingface_hub import hf_hub_download

    def _cached_download_compat(url: str, cache_dir: Optional[str] = None, force_filename: Optional[str] = None,
                                use_auth_token: Optional[str] = None, **kwargs) -> str:
        """Backfill removed huggingface_hub.cached_download for sentence-transformers 2.2.x."""
        parsed_url = urlparse(url)
        path_parts = [unquote(part) for part in parsed_url.path.split("/") if part]

        if "resolve" not in path_parts:
            raise ValueError(f"Unsupported Hugging Face Hub URL: {url}")

        resolve_index = path_parts.index("resolve")
        repo_id = "/".join(path_parts[:resolve_index])
        revision = path_parts[resolve_index + 1]
        filename = "/".join(path_parts[resolve_index + 2:])

        downloaded_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            cache_dir=cache_dir,
            token=use_auth_token,
            force_download=kwargs.get("force_download", False),
            local_files_only=kwargs.get("local_files_only", False),
            library_name=kwargs.get("library_name"),
            library_version=kwargs.get("library_version"),
            user_agent=kwargs.get("user_agent"),
            legacy_cache_layout=kwargs.get("legacy_cache_layout", False),
        )

        if not force_filename:
            return downloaded_path

        target_path = os.path.join(cache_dir or os.path.dirname(downloaded_path), force_filename)
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        shutil.copy2(downloaded_path, target_path)
        return target_path

    huggingface_hub.cached_download = _cached_download_compat

from sentence_transformers import SentenceTransformer
import faiss


class FAISSRetriever:
    """FAISS-based semantic document retriever with performance optimization."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize FAISS retriever with sentence transformer.
        
        Args:
            model_name: HuggingFace model for embeddings
        """
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        self.index = None
        self.documents = []
        self.metadata = []
        
    def build_index(self, documents: List[str], metadata: Optional[List[dict]] = None) -> float:
        """
        Build FAISS index from documents.
        
        Args:
            documents: List of document texts
            metadata: Optional metadata for each document
            
        Returns:
            Time taken to build index in seconds
        """
        start_time = time.time()
        
        # Generate embeddings
        embeddings = self.model.encode(documents, show_progress_bar=True)
        embeddings = np.array(embeddings).astype('float32')
        
        # Create FAISS index
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.index.add(embeddings)
        
        # Store documents and metadata
        self.documents = documents
        self.metadata = metadata or [{"doc_id": i} for i in range(len(documents))]
        
        build_time = time.time() - start_time
        return build_time
    
    def retrieve(self, query: str, top_k: int = 5) -> Tuple[List[str], List[float], float]:
        """
        Retrieve top-k similar documents.
        
        Args:
            query: Query text
            top_k: Number of results to return
            
        Returns:
            Tuple of (documents, scores, retrieval_time_ms)
        """
        start_time = time.time()
        
        # Encode query
        query_embedding = self.model.encode([query])
        query_embedding = np.array(query_embedding).astype('float32')
        
        # Search
        distances, indices = self.index.search(query_embedding, min(top_k, len(self.documents)))
        
        retrieval_time_ms = (time.time() - start_time) * 1000
        
        # Extract results
        results = []
        scores = []
        for idx, distance in zip(indices[0], distances[0]):
            results.append(self.documents[idx])
            scores.append(float(distance))
            
        return results, scores, retrieval_time_ms
    
    def add_documents(self, new_documents: List[str], new_metadata: Optional[List[dict]] = None):
        """
        Add new documents to existing index.
        
        Args:
            new_documents: New document texts
            new_metadata: Optional metadata for new documents
        """
        all_docs = self.documents + new_documents
        all_metadata = self.metadata + (new_metadata or [{"doc_id": i + len(self.documents)} 
                                                          for i in range(len(new_documents))])
        self.build_index(all_docs, all_metadata)
        
    def get_stats(self) -> dict:
        """Get retriever statistics."""
        return {
            "total_documents": len(self.documents) if self.documents else 0,
            "embedding_dimension": self.embedding_dim,
            "model_name": self.model.get_model_names() if hasattr(self.model, 'get_model_names') else "unknown"
        }
