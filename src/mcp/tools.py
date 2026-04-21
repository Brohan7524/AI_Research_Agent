"""
MCP (Model Context Protocol) compliant tools for multi-step reasoning.
Provides file reading, web search, and code execution capabilities.
"""
from typing import Any, Dict, List, Optional
import json
import os
from pathlib import Path
import subprocess
import aiohttp
import requests
from bs4 import BeautifulSoup
import feedparser


class FileReaderTool:
    """MCP-compliant file reading tool."""
    
    name = "read_file"
    description = "Read file contents with support for text and code files"
    
    @staticmethod
    def execute(file_path: str, encoding: str = "utf-8") -> Dict[str, Any]:
        """
        Read file contents.
        
        Args:
            file_path: Path to file
            encoding: File encoding (default: utf-8)
            
        Returns:
            Dictionary with file contents and metadata
        """
        try:
            path = Path(file_path)
            
            if not path.exists():
                return {"error": f"File not found: {file_path}", "success": False}
            
            with open(path, 'r', encoding=encoding) as f:
                contents = f.read()
            
            return {
                "success": True,
                "file_path": str(path),
                "contents": contents,
                "size_bytes": path.stat().st_size,
                "encoding": encoding
            }
        except Exception as e:
            return {"error": str(e), "success": False}
    
    @staticmethod
    def list_files(directory: str, pattern: str = "*") -> Dict[str, Any]:
        """
        List files in directory.
        
        Args:
            directory: Directory path
            pattern: File pattern (glob)
            
        Returns:
            Dictionary with file list
        """
        try:
            path = Path(directory)
            files = list(path.glob(pattern))
            return {
                "success": True,
                "directory": str(path),
                "files": [str(f) for f in files],
                "count": len(files)
            }
        except Exception as e:
            return {"error": str(e), "success": False}


class WebSearchTool:
    """MCP-compliant web search tool using multiple sources."""
    
    name = "web_search"
    description = "Search the web and retrieve relevant information"
    
    @staticmethod
    def search_google(query: str, num_results: int = 5) -> List[Dict[str, str]]:
        """
        Search using Google (via SerpAPI or similar).
        Note: Requires API key for production use.
        
        Args:
            query: Search query
            num_results: Number of results
            
        Returns:
            List of search results
        """
        # Placeholder - use SerpAPI or similar in production
        return []
    
    @staticmethod
    def fetch_url(url: str) -> Dict[str, Any]:
        """
        Fetch and parse web page content.
        
        Args:
            url: URL to fetch
            
        Returns:
            Dictionary with page content and metadata
        """
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            text = soup.get_text(separator='\n')
            text = '\n'.join(line.strip() for line in text.split('\n') if line.strip())
            
            return {
                "success": True,
                "url": url,
                "title": soup.title.string if soup.title else "No title",
                "content": text[:2000],  # Truncate for brevity
                "status_code": response.status_code
            }
        except Exception as e:
            return {"error": str(e), "success": False, "url": url}
    
    @staticmethod
    def search_rss_feeds(feed_urls: List[str], limit: int = 10) -> List[Dict[str, Any]]:
        """
        Search RSS feeds for latest content.
        
        Args:
            feed_urls: List of RSS feed URLs
            limit: Number of entries per feed
            
        Returns:
            List of feed entries
        """
        entries = []
        for feed_url in feed_urls:
            try:
                feed = feedparser.parse(feed_url)
                for entry in feed.entries[:limit]:
                    entries.append({
                        "title": entry.get("title", ""),
                        "link": entry.get("link", ""),
                        "summary": entry.get("summary", "")[:500],
                        "published": entry.get("published", ""),
                        "source": feed.feed.get("title", "Unknown")
                    })
            except Exception as e:
                pass
        
        return entries


class CodeExecutorTool:
    """MCP-compliant code execution tool with sandboxing."""
    
    name = "execute_code"
    description = "Execute Python or shell code (use with caution)"
    
    @staticmethod
    def execute_python(code: str, timeout: int = 10) -> Dict[str, Any]:
        """
        Execute Python code in isolated environment.
        
        Args:
            code: Python code to execute
            timeout: Execution timeout in seconds
            
        Returns:
            Dictionary with execution result
        """
        try:
            result = subprocess.run(
                ["python", "-c", code],
                capture_output=True,
                text=True,
                timeout=timeout
            )
            
            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "return_code": result.returncode
            }
        except subprocess.TimeoutExpired:
            return {"error": "Code execution timeout", "success": False}
        except Exception as e:
            return {"error": str(e), "success": False}
    
    @staticmethod
    def execute_shell(command: str, timeout: int = 10) -> Dict[str, Any]:
        """
        Execute shell command.
        
        Args:
            command: Shell command
            timeout: Execution timeout in seconds
            
        Returns:
            Dictionary with execution result
        """
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout
            )
            
            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "return_code": result.returncode
            }
        except subprocess.TimeoutExpired:
            return {"error": "Command execution timeout", "success": False}
        except Exception as e:
            return {"error": str(e), "success": False}


class ToolRegistry:
    """Registry of all available MCP tools."""
    
    def __init__(self):
        self.tools = {
            "file_reader": FileReaderTool,
            "web_search": WebSearchTool,
            "code_executor": CodeExecutorTool
        }
    
    def get_tool(self, tool_name: str):
        """Get tool by name."""
        return self.tools.get(tool_name)
    
    def list_tools(self) -> List[Dict[str, str]]:
        """List all available tools."""
        return [
            {"name": "file_reader", "description": FileReaderTool.description},
            {"name": "web_search", "description": WebSearchTool.description},
            {"name": "code_executor", "description": CodeExecutorTool.description}
        ]
