"""
Decision Module - Plan Generation

Generates executable Python code plans using LLM based on:
- User input and intent
- Available tools
- Memory context
- Planning strategy (conservative/exploratory)
"""

import re
from typing import Dict, Any, List
from pathlib import Path
from core.strategy import build_tool_descriptions, format_memory_context


async def generate_plan(
    user_input: str,
    perception: Dict[str, Any],
    memory_items: List[Dict[str, Any]],
    tool_descriptions: List[Any],
    prompt_path: str,
    step_num: int,
    max_steps: int,
    context: Any
) -> str:
    """
    Generate executable code plan using LLM
    
    Args:
        user_input: User query
        perception: Perception results (intent, entities, etc.)
        memory_items: Previous tool executions from session
        tool_descriptions: Available tools (filtered by selected servers)
        prompt_path: Path to decision prompt template
        step_num: Current step number
        max_steps: Maximum steps allowed
        context: AgentContext
        
    Returns:
        Python code string with async def solve() function
    """
    # Format memory context
    memory_context = format_memory_context(memory_items)
    
    # Load prompt template
    with open(prompt_path, 'r') as f:
        prompt_template = f.read()
    
    # Build tool descriptions JSON
    tool_schemas = context.dispatcher.get_tool_schemas(tool_descriptions)
    tools_json = build_tool_descriptions(
        tool_descriptions,
        context.agent_profile.strategy.planning_mode,
        perception.get('tool_hint')
    )
    
    # Format prompt
    prompt = prompt_template.format(
        tools=tools_json,
        user_input=user_input,
        memory=memory_context,
        perception=str(perception),
        step_num=step_num,
        max_steps=max_steps
    )
    
    # Call LLM to generate plan
    from modules.model_manager import ModelManager
    
    mm = ModelManager(context.agent_profile.llm.__dict__)
    
    response = await mm.generate_text(
        prompt=prompt,
        temperature=context.agent_profile.llm.temperature
    )
    
    # Extract code from markdown fences
    code_match = re.search(r'```python\s*(.*?)\s*```', response, re.DOTALL)
    if code_match:
        code = code_match.group(1)
    else:
        # Try without language specifier
        code_match = re.search(r'```\s*(.*?)\s*```', response, re.DOTALL)
        if code_match:
            code = code_match.group(1)
        else:
            code = response
    
    # Validate that code contains solve() function
    if 'def solve' not in code:
        raise ValueError("Generated plan does not contain 'def solve()' function")
    
    return code
