import os
from typing import Any, Dict, List, Optional
from langchain.schema import SystemMessage, HumanMessage, AIMessage
from .tools import ToolRegistry
from ..utils.llm_provider import LLMFactory


class MCPAgent:
    """Multi-step reasoning agent with MCP tools."""
    
    def __init__(
        self,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        max_iterations: int = 5,
        **llm_kwargs
    ):
        """
        Initialize agent.
        
        Args:
            llm_provider: LLM provider name
            llm_model: Model name for the selected provider
            max_iterations: Maximum reasoning iterations
        """
        self.llm_provider = llm_provider or os.getenv("LLM_PROVIDER", "ollama")
        if llm_model:
            llm_kwargs.setdefault("model", llm_model)

        self.llm = LLMFactory.create(self.llm_provider, **llm_kwargs)
        self.tool_registry = ToolRegistry()
        self.max_iterations = max_iterations
        self.conversation_history = []
    
    def execute_tool(self, tool_name: str, **kwargs) -> Dict[str, Any]:
        """
        Execute a registered tool.
        
        Args:
            tool_name: Name of tool to execute
            **kwargs: Tool arguments
            
        Returns:
            Tool execution result
        """
        tool_class = self.tool_registry.get_tool(tool_name)
        if not tool_class:
            return {"error": f"Tool not found: {tool_name}"}
        
        # Map tool names to methods
        if tool_name == "file_reader":
            if "list" in kwargs:
                return tool_class.list_files(**kwargs)
            else:
                return tool_class.execute(**kwargs)
        elif tool_name == "web_search":
            if "fetch_url" in kwargs.get("action", ""):
                return tool_class.fetch_url(kwargs.get("url", ""))
            else:
                return tool_class.search_rss_feeds(kwargs.get("feeds", []))
        elif tool_name == "code_executor":
            if kwargs.get("type") == "python":
                return tool_class.execute_python(kwargs.get("code", ""))
            else:
                return tool_class.execute_shell(kwargs.get("command", ""))
        
        return {"error": "Unknown tool operation"}
    
    def reason(self, query: str, available_tools: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Multi-step reasoning with tool use.
        
        Args:
            query: User query
            available_tools: List of available tools
            
        Returns:
            Final answer with reasoning trace
        """
        # Initialize conversation
        self.conversation_history = []
        tools_info = self._format_tools_info(available_tools)
        
        system_prompt = f"""You are an AI research agent with access to the following tools:

{tools_info}

Your task is to answer questions using a combination of these tools and reasoning.
When you need to use a tool, respond with:
<tool_call>
name: tool_name
args: {{...arguments as JSON...}}
</tool_call>

After tool execution, analyze the result and continue reasoning if needed.
Keep track of all steps taken."""
        
        # Add system message
        self.conversation_history.append(SystemMessage(content=system_prompt))
        
        # Add user query
        self.conversation_history.append(HumanMessage(content=query))
        
        # Reasoning loop
        reasoning_trace = []
        for iteration in range(self.max_iterations):
            try:
                # Get LLM response
                response_text = self.llm.chat(self.conversation_history)
                
                self.conversation_history.append(AIMessage(content=response_text))
                
                # Check if tool call is needed
                if "<tool_call>" in response_text:
                    # Parse tool call
                    tool_info = self._parse_tool_call(response_text)
                    if tool_info:
                        reasoning_trace.append({
                            "step": iteration + 1,
                            "action": "tool_call",
                            "tool": tool_info["name"],
                            "result": "executing..."
                        })
                        
                        # Execute tool
                        try:
                            result = self.execute_tool(tool_info["name"], **tool_info["args"])
                            reasoning_trace[-1]["result"] = result
                            
                            # Add result to conversation
                            self.conversation_history.append(
                                HumanMessage(content=f"Tool result: {result}")
                            )
                        except Exception as e:
                            reasoning_trace[-1]["result"] = {"error": str(e)}
                            self.conversation_history.append(
                                HumanMessage(content=f"Tool error: {str(e)}")
                            )
                else:
                    # No more tool calls, extract final answer
                    reasoning_trace.append({
                        "step": iteration + 1,
                        "action": "final_answer",
                        "content": response_text
                    })
                    break
            
            except Exception as e:
                reasoning_trace.append({
                    "step": iteration + 1,
                    "action": "error",
                    "error": str(e)
                })
                break
        
        return {
            "query": query,
            "reasoning_trace": reasoning_trace,
            "final_response": self.conversation_history[-1].content if self.conversation_history else "No response",
            "iterations": len(reasoning_trace)
        }
    
    def _format_tools_info(self, available_tools: Optional[List[str]] = None) -> str:
        """Format available tools for prompt."""
        tools = self.tool_registry.list_tools()
        if available_tools:
            tools = [t for t in tools if t["name"] in available_tools]
        
        return "\n".join([f"- {t['name']}: {t['description']}" for t in tools])
    
    def _parse_tool_call(self, response: str) -> Optional[Dict[str, Any]]:
        """Parse tool call from LLM response."""
        try:
            import re
            import json
            
            # Extract tool call block
            match = re.search(r'<tool_call>\s*name:\s*(\w+)\s*args:\s*({.*?})\s*</tool_call>', 
                            response, re.DOTALL)
            if match:
                tool_name = match.group(1)
                args_str = match.group(2)
                args = json.loads(args_str)
                return {"name": tool_name, "args": args}
        except:
            pass
        
        return None
