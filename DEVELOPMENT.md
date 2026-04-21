# Development Guide

## Setting Up Development Environment

### Prerequisites
- Python 3.10+
- pip or conda
- Git
- Docker & Docker Compose (optional)

### Local Development Setup

1. **Clone and navigate to project**
```bash
cd AI_Research_Agent
```

2. **Create virtual environment**
```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n ai-agent python=3.10
conda activate ai-agent
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

4. **Set up environment variables**
```bash
cp .env.example .env
# Edit .env with your OpenAI API key
```

## Project Structure

```
AI_Research_Agent/
├── backend/
│   └── main.py                    # FastAPI app
├── frontend/
│   └── app.py                     # Streamlit app
├── src/
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── retriever.py           # FAISS retriever
│   │   └── pipeline.py            # RAG pipeline
│   ├── mcp/
│   │   ├── __init__.py
│   │   ├── tools.py               # MCP tool implementations
│   │   └── agent.py               # Reasoning agent
│   └── utils/
│       ├── __init__.py
│       └── helpers.py             # Utilities
├── data/                          # Document storage
├── .github/
│   └── copilot-instructions.md
├── requirements.txt               # Dependencies
├── requirements-dev.txt           # Dev dependencies
├── .env.example                   # Environment template
├── .gitignore
├── Dockerfile                     # Backend container
├── Dockerfile.streamlit           # Frontend container
├── docker-compose.yml
├── README.md                      # Main documentation
├── QUICKSTART.md                  # Quick start guide
├── test_components.py             # Tests
└── config.yaml.example            # Config template
```

## Running Services

### Development Mode

**Terminal 1 - Backend:**
```bash
python -m uvicorn backend.main:app --reload --port 8000
```

**Terminal 2 - Frontend:**
```bash
streamlit run frontend/app.py
```

Access at:
- Frontend: http://localhost:8501
- Backend: http://localhost:8000
- API Docs: http://localhost:8000/docs

### Docker Mode

```bash
docker-compose up --build

# Services:
# - Frontend: http://localhost:8501
# - Backend: http://localhost:8000
```

## Code Style & Quality

### Formatting
```bash
# Format code with black
black src/ backend/ frontend/ test_components.py

# Check style with flake8
flake8 src/ backend/ frontend/ test_components.py

# Type checking
mypy src/ backend/ frontend/
```

### Testing
```bash
# Run tests
pytest test_components.py -v

# With coverage
pytest test_components.py --cov=src --cov=backend --cov=frontend
```

## Adding New Features

### Adding a New MCP Tool

1. **Create tool class in `src/mcp/tools.py`**:
```python
class NewToolTool:
    name = "new_tool"
    description = "Description of the tool"
    
    @staticmethod
    def execute(param1: str) -> Dict[str, Any]:
        """Implementation"""
        return {"success": True, "result": "..."}
```

2. **Register in ToolRegistry**:
```python
# In ToolRegistry.__init__()
self.tools["new_tool"] = NewToolTool
```

3. **Add to agent reasoning logic** (src/mcp/agent.py)

4. **Test the tool**:
```bash
pytest test_components.py::TestMCPTools -v
```

### Adding a New RAG Feature

1. **Extend FAISSRetriever or RAGPipeline** in `src/rag/`
2. **Add corresponding endpoint** in `backend/main.py`
3. **Update frontend** in `frontend/app.py`
4. **Write tests** in `test_components.py`
5. **Update documentation** in `README.md`

### Adding a New API Endpoint

1. **Define request/response models** in `backend/main.py`:
```python
class NewRequest(BaseModel):
    param1: str
    param2: int = 5

class NewResponse(BaseModel):
    result: str
    metadata: dict
```

2. **Create endpoint**:
```python
@app.post("/new-endpoint")
async def new_endpoint(request: NewRequest):
    # Implementation
    return NewResponse(result="...", metadata={})
```

3. **Document in API docs** (docstring)
4. **Test with curl** or API docs UI

### Adding Frontend Components

1. **Create new Streamlit section** in `frontend/app.py`
2. **Call backend endpoints**:
```python
response = requests.post(f"{API_BASE_URL}/new-endpoint", json={...})
```

3. **Display results with Streamlit widgets**
4. **Add error handling**
5. **Test locally**

## Debugging

### Backend Debug
```python
# Use logging
import logging
logger = logging.getLogger(__name__)
logger.info(f"Debug message: {variable}")

# Or interactive debugging
import pdb; pdb.set_trace()
```

### API Testing
```bash
# Test endpoint
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "test"}'

# View live API docs
open http://localhost:8000/docs
```

### Frontend Debug
```python
# Use st.write() for debugging
st.write(f"Debug: {variable}")

# Check browser console for errors
# Streamlit logs are in terminal
```

## Performance Optimization

### Retriever Optimization
- Use `all-MiniLM-L6-v2` for CPU, larger models for GPU
- Reduce `top_k` for faster retrieval
- Enable caching for frequent queries
- Use index partitioning for >1000 documents

### API Optimization
- Add async/await for I/O operations
- Batch requests when possible
- Implement request caching
- Use connection pooling

### Frontend Optimization
- Lazy load components
- Cache API responses in session state
- Optimize image sizes
- Minimize re-renders

## Deployment

### Production Checklist
- [ ] Set production OpenAI API key
- [ ] Enable CORS with specific origins
- [ ] Add authentication
- [ ] Set up logging
- [ ] Configure rate limiting
- [ ] Use environment variables for all secrets
- [ ] Enable HTTPS
- [ ] Set up monitoring/alerts
- [ ] Performance test with expected load
- [ ] Create backup strategy

### Deployment Options

**Docker Compose** (Local/Small):
```bash
docker-compose up
```

**Kubernetes** (Enterprise):
- Create ConfigMaps for configuration
- Create Secrets for API keys
- Use ingress for API/frontend routing
- Set resource limits and requests

**Cloud Platforms**:
- AWS: ECS, Lambda, EC2
- GCP: Cloud Run, App Engine
- Azure: Container Instances, App Service

## Troubleshooting

### Import Errors
```bash
# Ensure PYTHONPATH includes project root
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

### Module Not Found
```bash
# Reinstall dependencies
pip install --force-reinstall -r requirements.txt
```

### Port Already in Use
```bash
# Change port
python -m uvicorn backend.main:app --port 8001
streamlit run frontend/app.py --server.port 8502
```

### FAISS Build Issues
```bash
# Install FAISS directly
pip install faiss-cpu  # or faiss-gpu
```

## Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Make changes and test locally
4. Format code (`black ...`)
5. Run tests (`pytest ...`)
6. Commit changes (`git commit -am 'Add amazing feature'`)
7. Push to branch (`git push origin feature/amazing-feature`)
8. Open Pull Request

## Resources

- [LangChain Documentation](https://python.langchain.com/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [FAISS Documentation](https://github.com/facebookresearch/faiss)
- [OpenAI API Documentation](https://platform.openai.com/docs)

## Getting Help

- Check [README.md](README.md) for general information
- Review [QUICKSTART.md](QUICKSTART.md) for setup issues
- Check existing issues on GitHub
- Create a new issue with detailed description
- Include error logs and steps to reproduce
