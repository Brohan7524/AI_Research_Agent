"""
RAG (Retrieval Augmented Generation) pipeline using LangChain.
Combines document retrieval with LLM for context-aware responses.
Supports multiple LLM providers (Ollama, HuggingFace, LLaMA-cpp, OpenAI).
"""
from typing import List, Optional
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.schema import Document
from .retriever import FAISSRetriever
from ..utils.llm_provider import LLMFactory


class RAGPipeline:
    """RAG pipeline for question answering over documents."""
    
    def __init__(self, retriever: FAISSRetriever, llm_provider: str = "ollama", **llm_kwargs):
        """
        Initialize RAG pipeline.
        
        Args:
            retriever: FAISS retriever instance
            llm_provider: LLM provider name (ollama, huggingface, llama-cpp, openai)
            **llm_kwargs: Additional arguments for LLM provider
        """
        self.retriever = retriever
        self.llm = LLMFactory.create(llm_provider, **llm_kwargs)
        
        # Define prompt template
        self.prompt_template = """Use the following pieces of context to answer the question.
If you don't know the answer, say you don't know.

Context:
{context}

Question: {question}

Answer:"""
        
        self.prompt = PromptTemplate(
            template=self.prompt_template,
            input_variables=["context", "question"]
        )
    
    def query(self, question: str, top_k: int = 5, metadata_filter: Optional[dict] = None) -> dict:
        """
        Query the RAG pipeline.
        
        Args:
            question: User question
            top_k: Number of retrieved documents
            metadata_filter: Optional filtering on metadata
            
        Returns:
            Dictionary with answer, sources, and metrics
        """
        # Retrieve relevant documents
        docs, scores, retrieval_time = self.retriever.retrieve(question, top_k=top_k)
        
        # Format context
        context = "\n\n".join([f"[Document {i+1}]\n{doc}" for i, doc in enumerate(docs)])
        
        # Generate answer
        input_text = self.prompt.format(context=context, question=question)
        
        try:
            answer = self.llm.invoke(input_text)
        except Exception as e:
            answer = f"Error generating response: {str(e)}"
        
        return {
            "answer": answer,
            "sources": docs,
            "scores": scores,
            "retrieval_time_ms": retrieval_time,
            "num_sources": len(docs)
        }
    
    def batch_query(self, questions: List[str], top_k: int = 5) -> List[dict]:
        """
        Process multiple questions.
        
        Args:
            questions: List of questions
            top_k: Number of retrieved documents per question
            
        Returns:
            List of results
        """
        return [self.query(q, top_k=top_k) for q in questions]
