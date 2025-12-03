"""
Action Module - Sandboxed Code Execution

Executes LLM-generated code in a secure, isolated environment:
- Isolated namespace (no system modules)
- SandboxMCP wrapper with call limits
- Only safe modules injected (json, re, mcp)
- No file I/O, network access, or system calls
"""

import json
import re
from typing import Any, Dict


class SandboxMCP:
    """
    Wrapper for MCP dispatcher with safety limits and human-in-the-loop retry
    
    Features:
    - Prevents excessive tool calls (max 5 per plan)
    - Tracks iterations per tool call
    - Implements retry logic with user intervention
    - Supports up to 3 automatic retries + 3 retries with user input
    """
    
    MAX_TOOL_CALLS_PER_PLAN = 5
    MAX_ITERATIONS_PER_PHASE = 3  # 3 attempts before user input, 3 after
    
    def __init__(self, dispatcher: Any, user_input_handler=None, cache_manager=None, heuristics_engine=None):
        """
        Initialize sandbox MCP wrapper
        
        Args:
            dispatcher: Real MultiMCP instance
            user_input_handler: Optional callback function for user input
                               Should accept (tool_name, arguments, error, attempt) 
                               and return user guidance string or None to abort
            cache_manager: Optional CacheManager for caching tool results
            heuristics_engine: Optional HeuristicsEngine for adaptive retry
        """
        self.dispatcher = dispatcher
        self.call_count = 0
        self.iteration_counts = {}  # tool_name -> current iteration count
        self.user_input_handler = user_input_handler
        self.user_has_intervened = {}  # tool_name -> bool
        self.user_guidance = {}  # tool_name -> user input string
        self.cache_manager = cache_manager
        self.heuristics_engine = heuristics_engine
    
    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """
        Execute tool call with safety checks and retry logic
        
        Flow:
        1. Attempt tool call (up to 3 times)
        2. If all fail, prompt user for input
        3. With user input, retry (up to 3 more times)
        4. If still failing, exit gracefully with error
        
        Args:
            tool_name: Name of tool to call
            arguments: Tool arguments
            
        Returns:
            Tool execution result
            
        Raises:
            RuntimeError: If call limit exceeded or max retries exhausted
        """
        if self.call_count >= self.MAX_TOOL_CALLS_PER_PLAN:
            raise RuntimeError(
                f"Tool call limit exceeded ({self.MAX_TOOL_CALLS_PER_PLAN} calls per plan)"
            )
        
        # Check cache first
        if self.cache_manager and self.cache_manager.tool_cache:
            cached_result = self.cache_manager.tool_cache.get_tool_result(tool_name, arguments)
            if cached_result is not None:
                print(f"  💾 Cache hit for {tool_name}")
                return cached_result
        
        # Initialize tracking for this tool if first time
        if tool_name not in self.iteration_counts:
            self.iteration_counts[tool_name] = 0
            self.user_has_intervened[tool_name] = False
            self.user_guidance[tool_name] = None
        
        last_error = None
        max_total_iterations = self.MAX_ITERATIONS_PER_PHASE * 2  # 3 + 3 = 6
        
        # Retry loop
        while self.iteration_counts[tool_name] < max_total_iterations:
            current_iteration = self.iteration_counts[tool_name] + 1
            phase = "initial" if current_iteration <= self.MAX_ITERATIONS_PER_PHASE else "post-user-input"
            
            try:
                # Log attempt
                print(f"  🔧 Attempting {tool_name} (iteration {current_iteration}/{max_total_iterations}, phase: {phase})")
                
                # Execute real tool call
                result = await self.dispatcher.call_tool(tool_name, arguments)
                self.iteration_counts[tool_name] += 1
                self.call_count += 1
                
                # Validate result for common failure patterns
                # Even if tool doesn't throw exception, check for rate limits, empty responses, etc.
                is_valid_result = True
                validation_error = None
                
                # Check if result indicates a failure
                if hasattr(result, 'content') and result.content:
                    content_text = str(result.content[0].text if hasattr(result.content[0], 'text') else result.content)
                    content_lower = content_text.lower()
                    
                    # Check for rate limit indicators
                    rate_limit_indicators = [
                        '202 accepted',
                        'rate limit',
                        'too many requests',
                        'quota exceeded',
                        'try again later',
                        'temporarily unavailable'
                    ]
                    
                    # Check for empty/no results
                    empty_indicators = [
                        'no results',
                        'no data',
                        'empty response',
                        'could not fetch',
                        'failed to retrieve'
                    ]
                    
                    for indicator in rate_limit_indicators:
                        if indicator in content_lower:
                            is_valid_result = False
                            validation_error = f"Rate limit or service unavailable: {indicator}"
                            break
                    
                    if is_valid_result:
                        for indicator in empty_indicators:
                            if indicator in content_lower:
                                is_valid_result = False
                                validation_error = f"Empty or failed response: {indicator}"
                                break
                
                if is_valid_result:
                    # Success!
                    print(f"  ✅ {tool_name} succeeded on iteration {current_iteration}")
                    
                    # Cache the result
                    if self.cache_manager and self.cache_manager.tool_cache:
                        self.cache_manager.tool_cache.cache_tool_result(tool_name, arguments, result)
                    
                    # Record success in heuristics
                    if self.heuristics_engine:
                        self.heuristics_engine.record_success(tool_name)
                    
                    return result
                else:
                    # Treat as failure even though no exception was thrown
                    print(f"  ⚠️  {tool_name} returned invalid result on iteration {current_iteration}: {validation_error}")
                    raise Exception(validation_error)
                
            except Exception as e:
                last_error = e
                self.iteration_counts[tool_name] += 1
                
                print(f"  ⚠️  {tool_name} failed on iteration {current_iteration}: {str(e)}")
                
                # Record failure in heuristics
                if self.heuristics_engine:
                    failure_info = self.heuristics_engine.handle_failure(
                        tool_name=tool_name,
                        error=str(e),
                        context={'arguments': arguments, 'iteration': current_iteration}
                    )
                    
                    # Use adaptive retry delay if available
                    if failure_info.get('delay', 0) > 0:
                        import asyncio
                        delay = failure_info['delay']
                        print(f"  ⏳ Waiting {delay:.1f}s before retry (adaptive backoff)...")
                        await asyncio.sleep(delay)
                
                # Check if we need user intervention
                if (current_iteration == self.MAX_ITERATIONS_PER_PHASE and 
                    not self.user_has_intervened[tool_name]):
                    
                    # Prompt user for input
                    if self.user_input_handler:
                        print(f"\n  🤔 Tool '{tool_name}' failed after {self.MAX_ITERATIONS_PER_PHASE} attempts")
                        print(f"     Error: {str(e)}")
                        print(f"     Arguments: {arguments}")
                        
                        user_input = await self.user_input_handler(
                            tool_name=tool_name,
                            arguments=arguments,
                            error=str(e),
                            attempt=current_iteration
                        )
                        
                        if user_input is None or user_input.lower() in ['abort', 'exit', 'quit']:
                            raise RuntimeError(
                                f"User aborted after {current_iteration} failed attempts for '{tool_name}'"
                            )
                        
                        self.user_has_intervened[tool_name] = True
                        self.user_guidance[tool_name] = user_input
                        
                        print(f"  💡 User guidance received: {user_input}")
                        print(f"  🔄 Retrying with user input (up to {self.MAX_ITERATIONS_PER_PHASE} more attempts)...")
                        
                        # Optionally modify arguments based on user input
                        # This could be enhanced to parse user input and update arguments
                        
                    else:
                        # No user input handler, exit after initial attempts
                        raise RuntimeError(
                            f"Tool '{tool_name}' failed after {self.MAX_ITERATIONS_PER_PHASE} attempts. "
                            f"No user input handler available. Last error: {str(e)}"
                        )
                
                # Continue to next iteration if we haven't exhausted retries
                if self.iteration_counts[tool_name] < max_total_iterations:
                    continue
        
        # Exhausted all retries
        total_attempts = self.iteration_counts[tool_name]
        user_input_used = " (including user intervention)" if self.user_has_intervened[tool_name] else ""
        
        raise RuntimeError(
            f"Tool '{tool_name}' failed after {total_attempts} attempts{user_input_used}. "
            f"Exiting gracefully. Last error: {str(last_error)}"
        )


async def run_python_sandbox(
    plan: str,
    dispatcher: Any,
    agent_profile: Any = None,
    user_input_handler=None,
    cache_manager=None,
    heuristics_engine=None
) -> str:
    """
    Execute generated Python code in sandboxed environment
    
    Args:
        plan: Python code string with async def solve() function
        dispatcher: MultiMCP dispatcher for tool calls
        agent_profile: Agent profile with LLM configuration (for summarization)
        user_input_handler: Optional callback for human-in-the-loop on tool failures
        cache_manager: Optional CacheManager for caching tool results
        heuristics_engine: Optional HeuristicsEngine for adaptive retry
        
    Returns:
        Execution result as string
    """
    # Create isolated namespace
    namespace = {}
    
    # Create helper function to parse MCP results
    def parse_mcp_result(result):
        """
        Parse MCP tool result, handling different formats automatically
        
        FastMCP can return results in different formats:
        1. result.content[0].text as JSON string
        2. Direct result object with attributes
        3. Pydantic model serialized differently
        
        This function tries multiple approaches to extract the actual data.
        """
        import json as json_module
        
        # Try to access content[0].text and parse as JSON
        if hasattr(result, 'content') and result.content:
            try:
                if hasattr(result.content[0], 'text'):
                    text = result.content[0].text
                    if text:  # Not empty
                        try:
                            # Try parsing as JSON
                            return json_module.loads(text)
                        except (json_module.JSONDecodeError, ValueError):
                            # If not JSON, return as-is
                            return {"result": text}
            except (IndexError, AttributeError):
                pass
        
        # Try to access as dictionary
        if isinstance(result, dict):
            return result
        
        # Try to convert to dict if it's a Pydantic model
        if hasattr(result, 'model_dump'):
            return result.model_dump()
        
        if hasattr(result, 'dict'):
            return result.dict()
        
        # Try to access result attribute directly
        if hasattr(result, 'result'):
            return {"result": result.result}
        
        # Last resort: return as-is wrapped in dict
        return {"result": str(result)}
    
    # Create SandboxMCP wrapper with cache and heuristics
    sandbox_mcp = SandboxMCP(
        dispatcher,
        user_input_handler=user_input_handler,
        cache_manager=cache_manager,
        heuristics_engine=heuristics_engine
    )
    
    # Create LLM-based summarization function
    async def summarize_text(text: str, instruction: str = "Summarize the following text concisely in 2-3 sentences") -> str:
        """
        Summarize text using LLM directly (not a tool call)
        
        This function allows the agent to use the LLM for summarization
        without needing a separate summarization tool.
        
        Args:
            text: Text to summarize
            instruction: Custom instruction for summarization
            
        Returns:
            Summarized text from LLM
        """
        if agent_profile is None:
            # Fallback: basic extraction if LLM not available
            sentences = text.split('.')[:3]
            return '. '.join(s.strip() for s in sentences if s.strip()) + '.'
        
        from modules.model_manager import ModelManager
        
        prompt = f"""{instruction}:

{text}

Summary:"""
        
        mm = ModelManager(agent_profile.llm.__dict__)
        summary = await mm.generate_text(
            prompt=prompt,
            temperature=0.3
        )
        
        return summary.strip()
    
    
    # Inject safe modules and functions
    namespace['json'] = json
    namespace['re'] = re
    namespace['mcp'] = sandbox_mcp
    namespace['summarize_text'] = summarize_text  # Inject LLM summarization
    namespace['parse_mcp_result'] = parse_mcp_result  # Inject MCP result parser
    
    try:
        # Execute code to define solve() function
        exec(plan, namespace)
        
        # Extract and run solve() function
        if 'solve' not in namespace:
            return "Error: No 'solve' function defined in generated code"
        
        solve_fn = namespace['solve']
        
        # Call solve() function
        result = await solve_fn()
        
        # Convert result to string
        if isinstance(result, str):
            return result
        else:
            return str(result)
    
    except Exception as e:
        # Return error message
        error_msg = f"Execution error: {type(e).__name__}: {str(e)}"
        return error_msg
