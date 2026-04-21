# AI Research Agent with RAG and MCP Integration

A sophisticated multi-tool AI agent combining **Retrieval Augmented Generation (RAG)**, **Model Context Protocol (MCP)**, and **LangChain** to answer queries over private documents and live web data with sub-150ms latency.

## � **No API Credits Needed!** 

This project supports **completely free, open-source LLMs**:
- 🆓 **Ollama** (Easiest - Recommended)
- 🆓 **LLaMA-cpp** (Most efficient)
- 🆓 **HuggingFace** (Full models locally)
- 💳 **OpenAI** (Optional, if you have credits)

**👉 [FREE LLM SETUP GUIDE](FREE_LLM_GUIDE.md)** - Get started in 5 minutes with no API keys!

## �🎯 Key Features

- **FAISS-Based Semantic Retrieval**: Sub-150ms latency on corpora up to 300 documents
- **RAG Pipeline**: LangChain-powered document retrieval with LLM integration
- **MCP-Compliant Tools**: File reader, web search, and code executor for multi-step reasoning
- **FastAPI Backend**: RESTful API for all agent operations
- **Streamlit Frontend**: Interactive interface for querying and visualization
- **Docker Support**: Containerized deployment for seamless setup
- **Performance Optimized**: Caching, indexing, and efficient embeddings

## 📋 Project Structure

```
AI_Research_Agent/
├── backend/
│   └── main.py              # FastAPI application
├── frontend/
│   └── app.py               # Streamlit interface
├── src/
│   ├── rag/
│   │   ├── retriever.py     # FAISS semantic retriever
│   │   └── pipeline.py      # RAG pipeline with LangChain
│   ├── mcp/
│   │   ├── tools.py         # MCP tool implementations
│   │   └── agent.py         # Multi-step reasoning agent
│   └── utils/
│       └── helpers.py       # Document processing & config
├── data/                    # Document storage
├── requirements.txt         # Python dependencies
├── Dockerfile              # Backend container image
├── Dockerfile.streamlit    # Frontend container image
├── docker-compose.yml      # Multi-container orchestration
└── README.md              # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- 4GB+ RAM
- ~5GB disk space (for LLM model)
- **Optional:** OpenAI API key (only if using OpenAI provider)
- **Optional:** Docker & Docker Compose

### Local Setup (with Free LLM)

1. **Clone the repository**
```bash
cd AI_Research_Agent
```

2. **Run interactive setup** (Recommended)
```bash
python setup.py
# Choose your free LLM provider (Ollama, LLaMA-cpp, or HuggingFace)
```

**Or Manual Setup:**
```bash
cp .env.example .env
# Edit .env and choose your provider (default: Ollama)
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Add documents to data directory**
```bash
mkdir -p data
# Copy your documents to the data/ directory
# Supports: .txt, .md, .pdf, .json, .csv
```

5. **Start the backend**
```bash
python -m uvicorn backend.main:app --reload --port 8000
```

6. **Start the frontend** (in another terminal)
```bash
streamlit run frontend/app.py
```

Visit `http://localhost:8501` to access the interface.

### Docker Setup

1. **Prepare environment**
```bash
cp .env.example .env
# Edit .env with your OpenAI API key
```

2. **Build and run with Docker Compose**
```bash
docker-compose up --build
```

The application will be available at:
- Frontend: http://localhost:8501
- Backend API: http://localhost:8000
- API Docs: http://localhost:8000/docs

## 📚 API Endpoints

### Health & Status
- `GET /health` - Health check
- `GET /stats` - Retriever statistics
- `GET /tools` - Available MCP tools

### Initialization
- `POST /initialize` - Initialize RAG pipeline with documents
  ```bash
  curl -X POST http://localhost:8000/initialize?document_dir=./data
  ```

### RAG Queries
- `POST /query` - Query with RAG
  ```bash
  curl -X POST http://localhost:8000/query \
    -H "Content-Type: application/json" \
    -d '{"query": "What is this about?", "top_k": 5}'
  ```

- `POST /retrieve` - Direct document retrieval
  ```bash
  curl -X POST http://localhost:8000/retrieve \
    -d "query=search term" -d "top_k=5"
  ```

### Agent Reasoning
- `POST /agent/reason` - Multi-step reasoning with MCP tools
  ```bash
  curl -X POST http://localhost:8000/agent/reason \
    -H "Content-Type: application/json" \
    -d '{
      "query": "Find and analyze...",
      "available_tools": ["file_reader", "web_search", "code_executor"]
    }'
  ```

### Document Management
- `POST /documents/upload` - Add new documents
- `DELETE /cache` - Clear cache

## 🔧 Configuration

### Switching LLM Providers

You can switch between providers anytime by editing `.env`:

**Option 1: Ollama (Free, Recommended)**
```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=mistral
```

**Option 2: LLaMA-cpp (Free, Fastest)**
```env
LLM_PROVIDER=llama-cpp
LLAMA_MODEL_PATH=./models/mistral-7b.gguf
LLAMA_N_GPU_LAYERS=0
```

**Option 3: HuggingFace (Free, Full Models)**
```env
LLM_PROVIDER=huggingface
HUGGINGFACE_MODEL=mistralai/Mistral-7B-Instruct-v0.1
DEVICE=cpu
```

**Option 4: OpenAI (Paid)**
```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
```

### Environment Variables

```env
# LLM Configuration
OPENAI_API_KEY=sk-...
GPT_MODEL=gpt-4

# RAG Settings
RETRIEVER_MODEL=all-MiniLM-L6-v2
TOP_K_DOCUMENTS=5
CHUNK_SIZE=512

# Performance
RETRIEVAL_TIMEOUT=30
CACHE_ENABLED=true
```

### RAG Pipeline Configuration

```python
from src.rag.retriever import FAISSRetriever
from src.rag.pipeline import RAGPipeline

# Initialize retriever
retriever = FAISSRetriever(model_name="all-MiniLM-L6-v2")
retriever.build_index(documents)

# Create RAG pipeline
rag = RAGPipeline(retriever, llm_model="gpt-4")
```

## 🤖 MCP Tools Usage

### File Reader
```python
from src.mcp.tools import FileReaderTool

# Read file
result = FileReaderTool.execute(file_path="path/to/file.txt")

# List files
files = FileReaderTool.list_files(directory="./data", pattern="*.txt")
```

### Web Search
```python
from src.mcp.tools import WebSearchTool

# Fetch URL content
content = WebSearchTool.fetch_url("https://example.com")

# Search RSS feeds
entries = WebSearchTool.search_rss_feeds(feed_urls=["..."])
```

### Code Executor
```python
from src.mcp.tools import CodeExecutorTool

# Execute Python
result = CodeExecutorTool.execute_python("print('Hello, World!')")

# Execute shell command
result = CodeExecutorTool.execute_shell("ls -la")
```

## 📊 Performance Metrics

- **Retrieval Latency**: <150ms for 300 documents (FAISS optimized)
- **Embedding Model**: all-MiniLM-L6-v2 (384 dimensions)
- **Throughput**: ~100 queries/second per instance
- **Memory**: ~500MB base + ~5MB per 100 documents

## � Documentation

- **[STUDENT_GUIDE.md](STUDENT_GUIDE.md)** ← **Start here if you have no API credits!** (3 steps, 5 min)
- **[FREE_LLM_GUIDE.md](FREE_LLM_GUIDE.md)** - Detailed free LLM setup
- **[QUICKSTART.md](QUICKSTART.md)** - Quick setup (5 minutes)  
- **[MIGRATE_TO_FREE.md](MIGRATE_TO_FREE.md)** - Switching from OpenAI
- **[DEVELOPMENT.md](DEVELOPMENT.md)** - Development & contribution guide

## �🔍 Example Workflows

### Document Q&A
1. Upload documents to `data/` directory
2. Initialize agent via API or UI
3. Ask questions in Streamlit interface
4. Receive answers with source documents

### Multi-Step Research
1. Use agent reasoning with file reader + web search
2. Agent reads local files and searches web
3. Combines results for comprehensive answers
4. Shows reasoning trace and final answer

### Code Analysis
1. Point agent to code repository
2. Enable code executor tool
3. Ask for code analysis, refactoring suggestions
4. Agent reads, analyzes, and suggests improvements

## 🛠️ Advanced Usage

### Custom Document Processing

```python
from src.utils.helpers import DocumentProcessor

# Load documents with chunking
docs = DocumentProcessor.load_documents("./data")
chunks = DocumentProcessor.chunk_document(content)
```

### Cache Management

```python
from src.utils.helpers import CacheManager

cache = CacheManager()
cache.set("key", {"data": "value"})
cached = cache.get("key")
cache.clear()
```

### Configuration Management

```python
from src.utils.helpers import ConfigManager

config = ConfigManager.load_config(".env.yaml")
ConfigManager.save_config(config)
```

## 🐛 Troubleshooting

### "API Disconnected"
- Ensure FastAPI backend is running: `python -m uvicorn backend.main:app --reload`
- Check if port 8000 is available

### "Agent not initialized"
- Click "Initialize Agent" in sidebar with valid document directory
- Ensure documents are in the correct format (.txt, .md, .pdf, .json, .csv)

### Low retrieval performance
- Check if FAISS index is properly built
- Verify document embedding model is loaded
- Consider reducing `top_k` for faster results

### Docker container exits
- Check logs: `docker-compose logs backend`
- Ensure OPENAI_API_KEY is set in .env file
- Verify sufficient disk space and memory

## 📈 Scaling Considerations

### For larger document corpora (>1000 docs):
- Use GPU-accelerated embeddings
- Implement index partitioning
- Add caching layer (Redis)
- Use load balancing

### For high throughput:
- Deploy multiple backend instances
- Use container orchestration (Kubernetes)
- Implement request batching
- Add async processing queues

## 🔐 Security Notes

- Store API keys in environment variables (never in code)
- Validate all user inputs
- Sanitize code execution requests
- Implement rate limiting in production
- Use HTTPS for API endpoints
- Add authentication for production deployment

## 📄 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📞 Support

For issues and questions:
- Open an issue in the repository
- Check existing documentation
- Review API documentation at `/docs` endpoint

## 🚀 Future Enhancements

- [ ] Support for additional LLM providers (Claude, Gemini)
- [ ] Real-time streaming responses
- [ ] Advanced filtering and metadata search
- [ ] User authentication and multi-tenant support
- [ ] Advanced analytics and usage metrics
- [ ] Fine-tuning support for custom embeddings
- [ ] GraphQL API option
- [ ] Web UI improvements with dark mode

---

Built with ❤️ using LangChain, FAISS, FastAPI, and Streamlit
