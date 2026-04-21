"""
Unified LLM provider interface supporting multiple backends.
Supports: Ollama, HuggingFace, LLaMA-cpp, and OpenAI.
"""
from typing import Optional, Dict, Any
import os
from abc import ABC, abstractmethod
from langchain_openai import ChatOpenAI
from langchain.llms import LlamaCpp
from langchain.schema import SystemMessage, HumanMessage


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    def invoke(self, prompt: str) -> str:
        """Invoke the LLM with a prompt."""
        pass
    
    @abstractmethod
    def chat(self, messages: list) -> str:
        """Chat with the LLM using messages."""
        pass


class OllamaProvider(LLMProvider):
    """Ollama provider for running open-source models locally."""
    
    def __init__(self, model: str = "mistral", base_url: str = "http://localhost:11434"):
        """
        Initialize Ollama provider.
        
        Args:
            model: Model name (mistral, llama2, neural-chat, etc.)
            base_url: Ollama server URL
        """
        try:
            from langchain.llms import Ollama
            self.llm = Ollama(model=model, base_url=base_url)
            self.model = model
        except ImportError:
            raise ImportError("Ollama not installed. Install with: pip install ollama")
    
    def invoke(self, prompt: str) -> str:
        """Invoke Ollama."""
        try:
            return self.llm.invoke(prompt)
        except Exception as e:
            return f"Error: {str(e)}"
    
    def chat(self, messages: list) -> str:
        """Chat with Ollama."""
        # Format messages for chat
        formatted_messages = []
        for msg in messages:
            if hasattr(msg, 'content'):
                formatted_messages.append(msg.content)
            else:
                formatted_messages.append(str(msg))
        
        prompt = "\n".join(formatted_messages)
        return self.invoke(prompt)


class HuggingFaceProvider(LLMProvider):
    """HuggingFace provider for running models locally."""
    
    def __init__(self, model: str = "mistralai/Mistral-7B-Instruct-v0.1", device: str = "cpu"):
        """
        Initialize HuggingFace provider.
        
        Args:
            model: HuggingFace model identifier
            device: 'cpu' or 'cuda'
        """
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch
            
            self.model_name = model
            self.device = device
            self.tokenizer = AutoTokenizer.from_pretrained(model)
            self.model = AutoModelForCausalLM.from_pretrained(
                model,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                device_map="auto" if device == "cuda" else device
            )
        except ImportError:
            raise ImportError("HuggingFace transformers not installed. Install with: pip install transformers torch")
    
    def invoke(self, prompt: str) -> str:
        """Invoke HuggingFace model."""
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            outputs = self.model.generate(
                **inputs,
                max_length=1024,
                temperature=0.7,
                top_p=0.9,
                do_sample=True
            )
            return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        except Exception as e:
            return f"Error: {str(e)}"
    
    def chat(self, messages: list) -> str:
        """Chat with HuggingFace model."""
        prompt = "\n".join([msg.content if hasattr(msg, 'content') else str(msg) for msg in messages])
        return self.invoke(prompt)


class LlamaCppProvider(LLMProvider):
    """LLaMA-cpp provider for running quantized models locally."""
    
    def __init__(self, model_path: str = "./models/mistral-7b.gguf", n_gpu_layers: int = 0):
        """
        Initialize LLaMA-cpp provider.
        
        Args:
            model_path: Path to GGUF model file
            n_gpu_layers: Number of layers to offload to GPU (0 = CPU only)
        """
        try:
            from llama_cpp import Llama
            
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model not found: {model_path}")
            
            self.llm = Llama(
                model_path=model_path,
                n_gpu_layers=n_gpu_layers,
                n_threads=4
            )
        except ImportError:
            raise ImportError("llama-cpp-python not installed. Install with: pip install llama-cpp-python")
    
    def invoke(self, prompt: str) -> str:
        """Invoke LLaMA-cpp model."""
        try:
            response = self.llm(prompt, max_tokens=1024)
            return response['choices'][0]['text']
        except Exception as e:
            return f"Error: {str(e)}"
    
    def chat(self, messages: list) -> str:
        """Chat with LLaMA-cpp model."""
        # Convert to chat format
        prompt = self._format_chat(messages)
        return self.invoke(prompt)
    
    def _format_chat(self, messages: list) -> str:
        """Format messages as chat prompt."""
        formatted = []
        for msg in messages:
            if hasattr(msg, 'type'):
                role = msg.type
            elif hasattr(msg, 'role'):
                role = msg.role
            else:
                role = "user"
            
            content = msg.content if hasattr(msg, 'content') else str(msg)
            formatted.append(f"[{role}]: {content}")
        
        return "\n".join(formatted) + "\n[assistant]:"


class OpenAIProvider(LLMProvider):
    """OpenAI provider (fallback if student gets credits)."""
    
    def __init__(self, model: str = "gpt-4", api_key: Optional[str] = None):
        """
        Initialize OpenAI provider.
        
        Args:
            model: OpenAI model name
            api_key: API key (uses OPENAI_API_KEY env var if not provided)
        """
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not provided")
        
        self.llm = ChatOpenAI(model=model, api_key=api_key)
    
    def invoke(self, prompt: str) -> str:
        """Invoke OpenAI."""
        try:
            response = self.llm.invoke(prompt)
            return response.content
        except Exception as e:
            return f"Error: {str(e)}"
    
    def chat(self, messages: list) -> str:
        """Chat with OpenAI."""
        try:
            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            return f"Error: {str(e)}"


class LLMFactory:
    """Factory for creating LLM providers."""
    
    @staticmethod
    def create(provider: Optional[str] = None, **kwargs) -> LLMProvider:
        """
        Create LLM provider based on configuration.
        
        Args:
            provider: Provider name (ollama, huggingface, llama-cpp, openai)
            **kwargs: Provider-specific arguments
            
        Returns:
            LLM provider instance
        """
        provider = provider or os.getenv("LLM_PROVIDER", "ollama")
        
        if provider == "ollama":
            model = kwargs.get("model") or os.getenv("OLLAMA_MODEL", "mistral")
            base_url = kwargs.get("base_url") or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            return OllamaProvider(model=model, base_url=base_url)
        
        elif provider == "huggingface":
            model = kwargs.get("model") or os.getenv("HUGGINGFACE_MODEL", "mistralai/Mistral-7B-Instruct-v0.1")
            device = kwargs.get("device") or os.getenv("DEVICE", "cpu")
            return HuggingFaceProvider(model=model, device=device)
        
        elif provider == "llama-cpp":
            model_path = kwargs.get("model_path") or os.getenv("LLAMA_MODEL_PATH", "./models/mistral-7b.gguf")
            n_gpu_layers = int(kwargs.get("n_gpu_layers") or os.getenv("LLAMA_N_GPU_LAYERS", "0"))
            return LlamaCppProvider(model_path=model_path, n_gpu_layers=n_gpu_layers)
        
        elif provider == "openai":
            model = kwargs.get("model") or os.getenv("OPENAI_MODEL", "gpt-4")
            api_key = kwargs.get("api_key") or os.getenv("OPENAI_API_KEY")
            return OpenAIProvider(model=model, api_key=api_key)
        
        else:
            raise ValueError(f"Unknown provider: {provider}")
    
    @staticmethod
    def list_available() -> Dict[str, str]:
        """List available providers with descriptions."""
        return {
            "ollama": "Free - Run models locally with Ollama (recommended)",
            "huggingface": "Free - Run HuggingFace models locally (needs more memory)",
            "llama-cpp": "Free - Run quantized GGUF models (most efficient)",
            "openai": "Paid - Use OpenAI API (requires credits)"
        }
