"""
Perception Module - Intent Analysis and Server Selection

Analyzes user queries to:
- Extract intent and entities
- Suggest relevant tools
- Select appropriate MCP servers
"""

import json
import re
from typing import Dict, Any, List
from pathlib import Path


async def run_perception(context: Any, user_input: str) -> Dict[str, Any]:
    """
    Entry point for perception phase
    
    Args:
        context: AgentContext with model manager and server descriptions
        user_input: User query
        
    Returns:
        Perception result dictionary
    """
    return await extract_perception(
        user_input=user_input,
        mcp_server_descriptions=context.mcp_server_descriptions,
        model_manager=context.agent_profile
    )


async def extract_perception(
    user_input: str,
    mcp_server_descriptions: List[Dict[str, str]],
    model_manager: Any
) -> Dict[str, Any]:
    """
    Analyze user intent and select relevant MCP servers
    
    Args:
        user_input: User query
        mcp_server_descriptions: List of available MCP servers
        model_manager: Model manager for LLM calls
        
    Returns:
        Dictionary with intent, entities, tool_hint, selected_servers
    """
    # Build server catalog for LLM
    server_catalog = "Available MCP Servers:\n"
    for server in mcp_server_descriptions:
        server_catalog += f"\n- ID: {server['id']}\n"
        server_catalog += f"  Name: {server['name']}\n"
        server_catalog += f"  Description: {server['description']}\n"
    
    # Load perception prompt
    prompt_path = Path("prompts/perception_prompt.txt")
    with open(prompt_path, 'r') as f:
        prompt_template = f.read()
    
    # Format prompt
    prompt = prompt_template.format(
        servers_text=server_catalog,
        user_input=user_input
    )
    
    # Call LLM with low temperature for structured output
    from modules.model_manager import ModelManager
    
    # Create model manager instance
    mm = ModelManager(model_manager.llm.__dict__)
    
    response = await mm.generate_text(
        prompt=prompt,
        temperature=model_manager.llm.perception_temperature
    )
    
    # Parse JSON response
    try:
        # Extract JSON from response (handle markdown code blocks)
        json_match = re.search(r'```json\s*(\{.*?\})\s*```', response, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            # Try to find JSON object directly
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
            else:
                json_str = response
        
        perception_result = json.loads(json_str)
        
        # Validate required fields
        if 'selected_servers' not in perception_result:
            perception_result['selected_servers'] = [s['id'] for s in mcp_server_descriptions]
        
        return perception_result
    
    except json.JSONDecodeError as e:
        print(f"  ⚠️  Failed to parse JSON from LLM response: {e}")
        print(f"  Response: {response[:200]}...")
        
        # Return default perception
        return {
            'intent': 'unknown',
            'entities': [],
            'tool_hint': None,
            'selected_servers': [s['id'] for s in mcp_server_descriptions]
        }
