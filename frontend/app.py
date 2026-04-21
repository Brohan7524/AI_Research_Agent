"""
Streamlit frontend for AI Research Agent.
Interactive interface for querying documents and using agent tools.
"""
import streamlit as st
import requests
import json
from typing import List, Dict, Any
import os

# Page configuration
st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Styling
st.markdown("""
    <style>
    .main-header {
        color: #1f77b4;
        text-align: center;
        font-size: 2.5em;
        font-weight: bold;
        margin-bottom: 1em;
    }
    .section-header {
        color: #2ca02c;
        font-size: 1.5em;
        margin-top: 1.5em;
        border-bottom: 2px solid #2ca02c;
        padding-bottom: 0.5em;
    }
    .response-box {
        background-color: #f0f0f0;
        padding: 1em;
        border-radius: 5px;
        border-left: 4px solid #1f77b4;
        margin: 1em 0;
    }
    </style>
""", unsafe_allow_html=True)

# Configuration
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

# Initialize session state
if "initialized" not in st.session_state:
    st.session_state.initialized = False
if "query_history" not in st.session_state:
    st.session_state.query_history = []


def check_api_health():
    """Check if API is running."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=2)
        return response.status_code == 200
    except:
        return False


def initialize_agent(document_dir: str):
    """Initialize RAG pipeline with documents."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/initialize",
            params={"document_dir": document_dir if document_dir else None}
        )
        if response.status_code == 200:
            data = response.json()
            st.session_state.initialized = True
            st.success(f"✅ {data['message']}\nBuild time: {data['build_time_seconds']:.2f}s")
            return True
        else:
            st.error(f"❌ Initialization failed: {response.json()['detail']}")
            return False
    except Exception as e:
        st.error(f"❌ Error connecting to API: {str(e)}")
        return False


def query_rag(query: str, top_k: int = 5):
    """Query RAG pipeline."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/query",
            json={"query": query, "top_k": top_k, "use_rag": True}
        )
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"❌ Query failed: {response.json()['detail']}")
            return None
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        return None


def retrieve_documents(query: str, top_k: int = 5):
    """Retrieve documents directly."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/retrieve",
            params={"query": query, "top_k": top_k}
        )
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"❌ Retrieval failed: {response.json()['detail']}")
            return None
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        return None


def agent_reason(query: str, tools: List[str] = None):
    """Use agent for multi-step reasoning."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/agent/reason",
            json={"query": query, "available_tools": tools or ["file_reader", "web_search", "code_executor"]}
        )
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"❌ Agent reasoning failed: {response.json()['detail']}")
            return None
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        return None


def get_stats():
    """Get retriever statistics."""
    try:
        response = requests.get(f"{API_BASE_URL}/stats")
        if response.status_code == 200:
            return response.json()
    except:
        pass
    return None


def get_tools():
    """Get available MCP tools."""
    try:
        response = requests.get(f"{API_BASE_URL}/tools")
        if response.status_code == 200:
            return response.json()
    except:
        pass
    return None


# Main UI
st.markdown('<div class="main-header">🤖 AI Research Agent</div>', unsafe_allow_html=True)
st.markdown("Multi-tool AI agent with RAG and MCP integration for intelligent document analysis")

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    
    api_status = check_api_health()
    if api_status:
        st.success("✅ API Connected")
    else:
        st.error("❌ API Disconnected")
        st.info("Make sure the FastAPI backend is running on http://localhost:8000")
    
    st.markdown("### 📚 Initialization")
    doc_dir = st.text_input("Document Directory", value="./data")
    if st.button("Initialize Agent", key="init_btn"):
        if api_status:
            initialize_agent(doc_dir)
        else:
            st.error("API is not running")
    
    if st.session_state.initialized:
        stats = get_stats()
        if stats:
            st.markdown("### 📊 Statistics")
            st.metric("Documents", stats.get("total_documents", 0))
            st.metric("Embedding Dimension", stats.get("embedding_dimension", 0))
    
    st.markdown("### 🔧 Tools")
    tools_info = get_tools()
    if tools_info:
        for tool in tools_info["tools"]:
            st.caption(f"**{tool['name']}**: {tool['description']}")

# Main content
if not api_status:
    st.warning("⚠️ API is not running. Please start the FastAPI backend first.")
    st.code("python -m uvicorn backend.main:app --reload", language="bash")
else:
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 RAG Query", "📄 Document Retrieval", "🧠 Agent Reasoning", "📋 History"])
    
    # Tab 1: RAG Query
    with tab1:
        st.markdown('<div class="section-header">RAG-Powered Query</div>', unsafe_allow_html=True)
        
        if not st.session_state.initialized:
            st.warning("⚠️ Agent not initialized. Please initialize it first using the sidebar.")
        else:
            query = st.text_area("Ask a question about your documents:", key="rag_query")
            col1, col2 = st.columns([3, 1])
            
            with col1:
                if st.button("🔎 Query", key="query_btn"):
                    if query:
                        with st.spinner("Processing query..."):
                            result = query_rag(query, top_k=5)
                            
                            if result:
                                st.session_state.query_history.append(("RAG", query, result))
                                
                                st.markdown('<div class="response-box">', unsafe_allow_html=True)
                                st.markdown("#### 📝 Answer")
                                st.write(result["answer"])
                                st.markdown("</div>", unsafe_allow_html=True)
                                
                                if result["sources"]:
                                    st.markdown("#### 📚 Sources")
                                    for i, source in enumerate(result["sources"], 1):
                                        with st.expander(f"Source {i}"):
                                            st.text(source[:300] + "..." if len(source) > 300 else source)
                                
                                st.markdown(f"⏱️ Retrieval time: {result['retrieval_time_ms']:.2f}ms")
            
            with col2:
                top_k = st.number_input("Top K", min_value=1, max_value=10, value=5)
    
    # Tab 2: Document Retrieval
    with tab2:
        st.markdown('<div class="section-header">Direct Document Retrieval</div>', unsafe_allow_html=True)
        
        if not st.session_state.initialized:
            st.warning("⚠️ Agent not initialized. Please initialize it first using the sidebar.")
        else:
            retrieval_query = st.text_input("Search for similar documents:", key="retrieval_query")
            top_k_retrieval = st.slider("Number of results", min_value=1, max_value=10, value=5)
            
            if st.button("🔎 Retrieve", key="retrieve_btn"):
                if retrieval_query:
                    with st.spinner("Retrieving documents..."):
                        result = retrieve_documents(retrieval_query, top_k=top_k_retrieval)
                        
                        if result:
                            st.markdown(f"Found {result['count']} documents (⏱️ {result['retrieval_time_ms']:.2f}ms)")
                            
                            for i, (doc, score) in enumerate(zip(result["documents"], result["scores"]), 1):
                                with st.expander(f"Document {i} (Score: {score:.4f})"):
                                    st.text(doc[:500] + "..." if len(doc) > 500 else doc)
    
    # Tab 3: Agent Reasoning
    with tab3:
        st.markdown('<div class="section-header">Multi-Step Agent Reasoning</div>', unsafe_allow_html=True)
        
        agent_query = st.text_area("Query for agent reasoning:", key="agent_query")
        
        col1, col2 = st.columns(2)
        with col1:
            use_file_reader = st.checkbox("File Reader", value=True)
        with col2:
            use_web_search = st.checkbox("Web Search", value=True)
        
        col3, col4 = st.columns(2)
        with col3:
            use_code_executor = st.checkbox("Code Executor", value=True)
        with col4:
            use_rag = st.checkbox("RAG Context", value=True)
        
        if st.button("🧠 Reason", key="reason_btn"):
            if agent_query:
                tools = []
                if use_file_reader:
                    tools.append("file_reader")
                if use_web_search:
                    tools.append("web_search")
                if use_code_executor:
                    tools.append("code_executor")
                
                with st.spinner("Agent reasoning in progress..."):
                    result = agent_reason(agent_query, tools=tools)
                    
                    if result:
                        st.session_state.query_history.append(("Agent", agent_query, result))
                        
                        st.markdown("#### Reasoning Trace")
                        for step in result.get("reasoning_trace", []):
                            with st.expander(f"Step {step.get('step', '?')} - {step.get('action', 'unknown')}"):
                                st.write(step)
                        
                        st.markdown('<div class="response-box">', unsafe_allow_html=True)
                        st.markdown("#### 🎯 Final Response")
                        st.write(result.get("final_response", "No response"))
                        st.markdown("</div>", unsafe_allow_html=True)
    
    # Tab 4: History
    with tab4:
        st.markdown('<div class="section-header">Query History</div>', unsafe_allow_html=True)
        
        if st.session_state.query_history:
            for query_type, query_text, result in reversed(st.session_state.query_history):
                with st.expander(f"{query_type}: {query_text[:50]}..."):
                    st.write(result)
        else:
            st.info("No queries yet. Try running a query above!")
        
        if st.button("🗑️ Clear History"):
            st.session_state.query_history = []
            st.success("History cleared!")
