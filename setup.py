#!/usr/bin/env python3
import os
import sys
import platform
import subprocess
from pathlib import Path


def print_header(text):
    """Print a formatted header."""
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}\n")


def print_choice(num, text, desc=""):
    """Print a numbered choice."""
    if desc:
        print(f"  {num}. {text}")
        print(f"     {desc}")
    else:
        print(f"  {num}. {text}")


def get_choice(options):
    """Get user choice from options."""
    while True:
        try:
            choice = input("\nEnter your choice (number): ").strip()
            num = int(choice)
            if 1 <= num <= len(options):
                return num - 1
            print("Invalid choice. Try again.")
        except ValueError:
            print("Please enter a number.")


def setup_ollama():
    """Setup Ollama configuration."""
    print_header("Setting up Ollama")
    
    print("\nInstallation steps:")
    print("  1. Visit https://ollama.ai")
    print("  2. Download for your OS")
    print("  3. Install and run Ollama")
    print("  4. Open terminal and run: ollama pull mistral")
    
    
    models = [
        ("mistral", "7B"),
        ("neural-chat", "7B"),
        ("orca-mini", "3B"),
        ("llama2", "7B"),
    ]
    
    print("\Available models:")
    for i, (name, desc) in enumerate(models, 1):
        print_choice(i, name, desc)
    
    choice = get_choice(models)
    model = models[choice][0]
    
    config = {
        "LLM_PROVIDER": "ollama",
        "OLLAMA_BASE_URL": "http://localhost:11434",
        "OLLAMA_MODEL": model
    }
    
    print(f"\nDownloading model '{model}'...")
    print("   Run this command in your terminal:")
    print(f"   ollama pull {model}\n")
    
    return config


def setup_llama_cpp():
    """Setup LLaMA-cpp configuration."""
    print_header("Setting up LLaMA-cpp (FREE - Most Efficient)")
    
    print("LLaMA-cpp is fastest on CPU")
    print("\nSetup steps:")
    print("  1. Create 'models' folder: mkdir models")
    print("  2. Download GGUF model from HuggingFace")
    print("  3. Place in models/ folder")
    print("\nRecommended models:")
    print("  • Mistral-7B GGUF (Fastest)")
    print("  • Llama-2 Chat GGUF")
    print("  • Find more at: https://huggingface.co/TheBloke/")
    
    model_path = input("\nEnter path to GGUF model (e.g., ./models/mistral.gguf): ").strip()
    if not model_path:
        model_path = "./models/mistral-7b.gguf"
    
    gpu_layers = input("GPU layers (0 for CPU only, 20+ for GPU): ").strip()
    if not gpu_layers:
        gpu_layers = "0"
    
    config = {
        "LLM_PROVIDER": "llama-cpp",
        "LLAMA_MODEL_PATH": model_path,
        "LLAMA_N_GPU_LAYERS": gpu_layers
    }
    
    print(f"\nDownload model to: {model_path}")
    
    return config


def setup_huggingface():
    """Setup HuggingFace configuration."""
    print_header("Setting up HuggingFace")
    
    print("Run full HuggingFace models locally")
    print("\nPopular models:")
    print("  • mistralai/Mistral-7B-Instruct-v0.1")
    print("  • meta-llama/Llama-2-7b-chat-hf")
    print("  • Intel/neural-chat-7b-v3-1")
    
    model = input("\nEnter model name (or press Enter for Mistral): ").strip()
    if not model:
        model = "mistralai/Mistral-7B-Instruct-v0.1"
    
    device = input("Device (cpu or cuda): ").strip().lower()
    if device not in ["cpu", "cuda"]:
        device = "cpu"
    
    config = {
        "LLM_PROVIDER": "huggingface",
        "HUGGINGFACE_MODEL": model,
        "DEVICE": device
    }
    
    return config


def setup_openai():
    """Setup OpenAI configuration."""
    print_header("Setting up OpenAI")
    
    print("This requires OpenAI API credits")
    
    api_key = input("\ Enter your OpenAI API key (sk-...): ").strip()
    if not api_key:
        print("API key required for OpenAI")
        return None
    
    config = {
        "LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": api_key
    }
    
    return config


def write_env(config):
    """Write configuration to .env file."""
    env_content = """# === AI Research Agent Configuration ===
# Auto-generated setup
"""
    
    for key, value in config.items():
        env_content += f"{key}={value}\n"
    
    # Add default settings
    env_content += """
# === RAG Configuration ===
RETRIEVER_MODEL=all-MiniLM-L6-v2
TOP_K_DOCUMENTS=5
CHUNK_SIZE=512
CHUNK_OVERLAP=50

# === MCP Configuration ===
MCP_ENABLE_FILE_READER=true
MCP_ENABLE_WEB_SEARCH=true
MCP_ENABLE_CODE_EXECUTOR=true

# === Document Settings ===
DOCUMENT_DIRECTORY=./data
SUPPORTED_FORMATS=.txt,.md,.pdf,.json,.csv

# === Performance ===
CACHE_ENABLED=true
CACHE_DIR=.cache
RETRIEVAL_TIMEOUT=30
LLM_TEMPERATURE=0.7
LLM_MAX_TOKENS=1024

# === API Configuration ===
API_BASE_URL=http://localhost:8000
API_PORT=8000
"""
    
    env_path = Path(".env")
    env_path.write_text(env_content)
    print(f"Configuration written to {env_path}")


def main():
    """Main setup function."""
    print_header("AI Research Agent Setup")
    
    print("Welcome to the AI Research Agent!")
    print("\nChoose your LLM provider:")
    
    providers = [
        ("Ollama (FREE - Easiest)", "Download & run locally, no config needed"),
        ("LLaMA-cpp (FREE - Fastest)", "Most efficient on CPU"),
        ("HuggingFace (FREE - Full Models)", "Run full models locally"),
        ("OpenAI (PAID)", "High quality, requires credits"),
    ]
    
    for i, (name, desc) in enumerate(providers, 1):
        print_choice(i, name, desc)
    
    choice = get_choice(providers)
    
    config = None
    if choice == 0:
        config = setup_ollama()
    elif choice == 1:
        config = setup_llama_cpp()
    elif choice == 2:
        config = setup_huggingface()
    elif choice == 3:
        config = setup_openai()
    
    if config:
        write_env(config)
        
        print_header("Setup Complete!")
        print(f"\nYour {providers[choice][0].split()[0]} setup is ready!")
        
        if choice == 0:
            print("\nNext steps:")
            print("  1. Install Ollama from https://ollama.ai")
            print(f"  2. Download model: ollama pull {config['OLLAMA_MODEL']}")
            print("  3. Start backend: python -m uvicorn backend.main:app --reload")
            print("  4. Start frontend: streamlit run frontend/app.py")
            print("  5. Open http://localhost:8501")
        else:
            print("\nNext steps:")
            print("  1. Run: pip install -r requirements.txt")
            print("  2. Start backend: python -m uvicorn backend.main:app --reload")
            print("  3. Start frontend: streamlit run frontend/app.py")
            print("  4. Open http://localhost:8501")
        
    else:
        print("Setup cancelled")
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nSetup cancelled")
        sys.exit(0)
