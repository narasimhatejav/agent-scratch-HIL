"""
Strategy Selection and Tool Management

This module handles:
- Decision prompt selection based on planning mode
- Tool description formatting for LLM consumption
- Memory fallback logic for finding successful tools
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
import json


def select_decision_prompt_path(planning_mode: str, exploration_mode: str) -> str:
    """
    Select appropriate decision prompt based on strategy
    
    Args:
        planning_mode: "conservative" or "exploratory"
        exploration_mode: "parallel" or "sequential"
        
    Returns:
        Path to prompt template file
    """
    prompts_dir = Path("prompts")
    
    if planning_mode == "conservative":
        return str(prompts_dir / "decision_prompt_conservative.txt")
    elif planning_mode == "exploratory":
        if exploration_mode == "parallel":
            return str(prompts_dir / "decision_prompt_exploratory_parallel.txt")
        else:  # sequential
            return str(prompts_dir / "decision_prompt_exploratory_sequential.txt")
    else:
        # Default to conservative
        return str(prompts_dir / "decision_prompt_conservative.txt")


def build_tool_descriptions(
    tools: List[Any],
    planning_mode: str,
    tool_hint: Optional[str] = None
) -> str:
    """
    Format tool schemas for LLM consumption
    
    Args:
        tools: List of tool objects with schemas
        planning_mode: "conservative" or "exploratory"
        tool_hint: Optional hint to prioritize specific tool
        
    Returns:
        Formatted tool descriptions as JSON string
    """
    tool_schemas = []
    
    for tool in tools:
        schema = {
            'name': tool.name,
            'description': tool.description if hasattr(tool, 'description') else '',
            'inputSchema': tool.inputSchema if hasattr(tool, 'inputSchema') else {}
        }
        
        # In conservative mode with hint, prioritize hinted tool
        if planning_mode == "conservative" and tool_hint and tool.name == tool_hint:
            tool_schemas.insert(0, schema)  # Put at front
        else:
            tool_schemas.append(schema)
    
    return json.dumps(tool_schemas, indent=2)


def format_memory_context(memory_items: List[Dict[str, Any]]) -> str:
    """
    Format memory items for LLM context
    
    Args:
        memory_items: List of memory items from session
        
    Returns:
        Formatted memory context string
    """
    if not memory_items:
        return "No previous tool executions in this session."
    
    context_lines = ["Recent tool executions:"]
    
    for item in memory_items[-5:]:  # Last 5 items
        tool_name = item.get('tool_name', 'unknown')
        success = item.get('success', False)
        status = "✓" if success else "✗"
        
        context_lines.append(f"  {status} {tool_name}")
        
        # Add brief result if available
        if 'tool_result' in item:
            result = str(item['tool_result'])
            if len(result) > 100:
                result = result[:100] + "..."
            context_lines.append(f"    Result: {result}")
    
    return "\n".join(context_lines)


def format_conversation_history(relevant_history: List[Dict[str, Any]]) -> str:
    """
    Format relevant conversation history for LLM context
    
    Args:
        relevant_history: List of similar past conversations
        
    Returns:
        Formatted conversation history string
    """
    if not relevant_history:
        return "No relevant conversation history found."
    
    history_lines = ["Similar past queries:"]
    
    for idx, conv in enumerate(relevant_history, 1):
        query = conv.get('query', 'unknown')
        tools_used = conv.get('tools_used', [])
        answer = conv.get('answer', '')
        similarity = conv.get('similarity', 0.0)
        
        history_lines.append(f"\n{idx}. Query: {query}")
        history_lines.append(f"   Similarity: {similarity:.2f}")
        history_lines.append(f"   Tools used: {', '.join(tools_used)}")
        
        # Truncate long answers
        if len(answer) > 150:
            answer = answer[:150] + "..."
        history_lines.append(f"   Answer: {answer}")
    
    return "\n".join(history_lines)


def find_recent_successful_tools(memory_items: List[Dict[str, Any]], limit: int = 5) -> List[str]:
    """
    Find recently successful tools for memory fallback
    
    Args:
        memory_items: List of memory items
        limit: Maximum number of tools to return
        
    Returns:
        List of successful tool names
    """
    successful_tools = []
    
    for item in reversed(memory_items):  # Most recent first
        if item.get('success', False):
            tool_name = item.get('tool_name')
            if tool_name and tool_name not in successful_tools:
                successful_tools.append(tool_name)
                
                if len(successful_tools) >= limit:
                    break
    
    return successful_tools
