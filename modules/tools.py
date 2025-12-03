"""
Tool Utilities

Helper functions for formatting and managing tools.
"""

import json
from typing import List, Any, Dict


def summarize_tools(tools: List[Any]) -> str:
    """
    Format tool schemas for display
    
    Args:
        tools: List of tool objects
        
    Returns:
        Formatted string with tool summaries
    """
    lines = [f"Available Tools ({len(tools)}):"]
    
    for tool in tools:
        name = tool.name if hasattr(tool, 'name') else 'unknown'
        description = tool.description if hasattr(tool, 'description') else ''
        lines.append(f"\n- {name}")
        if description:
            lines.append(f"  {description}")
    
    return "\n".join(lines)


def format_tool_schemas(tools: List[Any]) -> List[Dict[str, Any]]:
    """
    Convert tools to LLM-friendly JSON format
    
    Args:
        tools: List of tool objects
        
    Returns:
        List of tool schemas as dictionaries
    """
    schemas = []
    
    for tool in tools:
        schema = {
            'name': tool.name if hasattr(tool, 'name') else 'unknown',
            'description': tool.description if hasattr(tool, 'description') else '',
            'inputSchema': tool.inputSchema if hasattr(tool, 'inputSchema') else {}
        }
        schemas.append(schema)
    
    return schemas
