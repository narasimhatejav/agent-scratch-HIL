"""
Main Agent Loop

This module implements the core cognitive cycle with two-level loop structure:
- Outer loop: Multi-step reasoning (up to max_steps iterations)
- Inner loop: Retry mechanism (lifelines per step for error recovery)

Phases:
1. PERCEPTION: Understand intent and select servers
2. PLANNING: Generate executable code plan
3. EXECUTION: Run sandboxed code
4. EVALUATION: Check for FINAL_ANSWER or FURTHER_PROCESSING_REQUIRED
"""

import re
from typing import Dict, Any, Optional
from core.context import AgentContext
from core.strategy import (
    select_decision_prompt_path,
    format_memory_context,
    format_conversation_history
)


class AgentLoop:
    """
    Main agent execution loop with multi-step reasoning and retry logic
    """
    
    def __init__(self, context: AgentContext):
        """
        Initialize agent loop with context
        
        Args:
            context: AgentContext with all necessary state and dependencies
        """
        self.context = context
        self.max_steps = context.agent_profile.strategy.max_steps
        self.max_lifelines = context.agent_profile.strategy.max_lifelines_per_step
        self.further_processing_count = 0  # Track consecutive FURTHER_PROCESSING_REQUIRED
        self.max_further_processing = 10  # Prompt user after 10 consecutive failures (effectively disabled for 3-step runs)
    
    async def run(self) -> Dict[str, Any]:
        """
        Execute the main agent loop
        
        Returns:
            Dictionary with result and success status
        """
        print(f"\n🤖 Starting agent loop (max {self.max_steps} steps, {self.max_lifelines} lifelines per step)")
        
        # Capture original query to preserve context across steps
        original_query = self.context.user_input
        
        # Outer loop: Multi-step reasoning
        for step in range(1, self.max_steps + 1):
            print(f"\n{'='*60}")
            print(f"STEP {step}/{self.max_steps}")
            print(f"{'='*60}")
            
            self.context.step = step
            lifelines_left = self.max_lifelines
            
            # Inner loop: Retry mechanism
            while lifelines_left > 0:
                print(f"\n💪 Lifelines remaining: {lifelines_left}")
                
                try:
                    # PHASE 1: PERCEPTION
                    print("\n🔍 Phase 1: PERCEPTION")
                    from modules.perception import run_perception
                    
                    perception = await run_perception(
                        context=self.context,
                        user_input=self.context.user_input
                    )
                    
                    print(f"  Intent: {perception.get('intent', 'unknown')}")
                    print(f"  Selected servers: {perception.get('selected_servers', [])}")
                    
                    # Filter tools by selected servers
                    selected_servers = perception.get('selected_servers', [])
                    if selected_servers:
                        selected_tools = self.context.dispatcher.get_tools_from_servers(selected_servers)
                    else:
                        selected_tools = self.context.dispatcher.get_all_tools()
                    
                    print(f"  Available tools: {len(selected_tools)}")
                    
                    # PHASE 2: PLANNING
                    print("\n📝 Phase 2: PLANNING")
                    from modules.decision import generate_plan
                    
                    # Select prompt based on strategy
                    prompt_path = select_decision_prompt_path(
                        planning_mode=self.context.agent_profile.strategy.planning_mode,
                        exploration_mode=self.context.agent_profile.strategy.exploration_mode
                    )
                    
                    print(f"  Strategy: {self.context.agent_profile.strategy.planning_mode}")
                    print(f"  Prompt: {prompt_path}")
                    
                    plan = await generate_plan(
                        user_input=self.context.user_input,
                        perception=perception,
                        memory_items=self.context.memory.get_session_items() if self.context.memory else [],
                        tool_descriptions=selected_tools,
                        prompt_path=prompt_path,
                        step_num=step,
                        max_steps=self.max_steps,
                        context=self.context
                    )
                    
                    print(f"  Generated plan:\n{plan}")
                    
                    # PHASE 3: EXECUTION
                    print("\n⚙️  Phase 3: EXECUTION")
                    
                    # Check if plan contains solve() function
                    if re.search(r"def solve", plan):
                        from modules.action import run_python_sandbox
                        
                        result = await run_python_sandbox(
                            plan=plan,
                            dispatcher=self.context.dispatcher,
                            agent_profile=self.context.agent_profile,
                            user_input_handler=self.context.user_input_handler,
                            cache_manager=self.context.cache_manager,
                            heuristics_engine=self.context.heuristics_engine
                        )
                        
                        # Show full result for debugging
                        if len(result) > 500:
                            print(f"  Execution result: {result[:500]}...")
                        else:
                            print(f"  Execution result: {result}")
                    else:
                        result = "Error: Generated plan does not contain 'def solve()' function"
                        print(f"  ✗ {result}")
                    
                    # PHASE 4: EVALUATION
                    print("\n🎯 Phase 4: EVALUATION")
                    
                    # Check for FINAL_ANSWER
                    if "FINAL_ANSWER:" in result:
                        # Check if this is a "giving up" FINAL_ANSWER
                        final_answer_text = result.split("FINAL_ANSWER:", 1)[1].lower()
                        giving_up_phrases = [
                            "could not determine",
                            "cannot determine", 
                            "cannot calculate",
                            "could not find",
                            "not available",
                            "information is not available",
                            "cannot be calculated",
                            "unable to determine",
                            "unable to calculate"
                        ]
                        
                        is_giving_up = any(phrase in final_answer_text for phrase in giving_up_phrases)
                        
                        if is_giving_up:
                            print("  ⚠️  Detected 'giving up' FINAL_ANSWER")
                            self.further_processing_count += 1
                            
                            # Check if we should prompt user
                            if self.further_processing_count >= self.max_further_processing:
                                print(f"\n  ⚠️  Agent gave up after {step} steps")
                                
                                # Prompt user for help if handler available
                                if self.context.user_input_handler:
                                    print("  🤔 Asking for human guidance...")
                                    
                                    user_guidance = await self.context.user_input_handler(
                                        tool_name="agent_giving_up",
                                        arguments={"query": original_query},
                                        error=f"Agent gave up after {step} steps. Last result: {result[:200]}",
                                        attempt=self.further_processing_count
                                    )
                                    
                                    if user_guidance and user_guidance.lower() not in ['abort', 'exit', 'quit']:
                                        print(f"  💡 User guidance: {user_guidance}")
                                        # Reset counter and update query with user guidance
                                        self.further_processing_count = 0
                                        self.context.user_input = f"Original Query: {original_query}\n\nUser Guidance: {user_guidance}\n\nPlease use this information to answer the query."
                                        print(f"  🔄 Retrying with user guidance...")
                                        break
                                    else:
                                        print("  🛑 User aborted")
                                        return {
                                            "result": "User aborted after agent gave up",
                                            "success": False,
                                            "steps_used": step
                                        }
                                else:
                                    print("  ⚠️  No user input handler available")
                                    return {
                                        "result": result,
                                        "success": False,
                                        "steps_used": step
                                    }
                            else:
                                # Continue to next step
                                print(f"  → Treating as FURTHER_PROCESSING_REQUIRED (count: {self.further_processing_count})")
                                self.context.user_input = f"Original Query: {original_query}\n\nPrevious attempt failed: {result}\n\nPlease try a different approach."
                                break
                        else:
                            # Genuine success FINAL_ANSWER
                            print("  ✓ Found FINAL_ANSWER")
                            self.further_processing_count = 0  # Reset on success
                            
                            # Save to memory
                            if self.context.memory:
                                self.context.memory.add_tool_output(
                                    tool_name="solve_sandbox",
                                    tool_args={"plan": plan},
                                    tool_result={"result": result},
                                    success=True,
                                    tags=["sandbox", f"step_{step}"]
                                )
                            
                            return {
                                "result": result,
                                "success": True,
                                "steps_used": step
                            }
                    
                    # Check for FURTHER_PROCESSING_REQUIRED
                    elif "FURTHER_PROCESSING_REQUIRED:" in result:
                        print("  → Further processing required")
                        self.further_processing_count += 1
                        
                        # Check if we're stuck in a loop
                        if self.further_processing_count >= self.max_further_processing:
                            print(f"\n  ⚠️  Detected {self.further_processing_count} consecutive FURTHER_PROCESSING_REQUIRED")
                            
                            # Prompt user for help if handler available
                            if self.context.user_input_handler:
                                print("  🤔 Asking for human guidance...")
                                
                                user_guidance = await self.context.user_input_handler(
                                    tool_name="semantic_search",
                                    arguments={"query": original_query},
                                    error=f"Agent is stuck after {step} steps. Last result: {result[:200]}",
                                    attempt=self.further_processing_count
                                )
                                
                                if user_guidance and user_guidance.lower() not in ['abort', 'exit', 'quit']:
                                    print(f"  💡 User guidance: {user_guidance}")
                                    # Reset counter and update query with user guidance
                                    self.further_processing_count = 0
                                    self.context.user_input = f"Original Query: {original_query}\n\nUser Guidance: {user_guidance}\n\nPlease try again with this guidance."
                                    print(f"  🔄 Retrying with user guidance...")
                                    break
                                else:
                                    print("  🛑 User aborted")
                                    return {
                                        "result": "User aborted after agent got stuck",
                                        "success": False,
                                        "steps_used": step
                                    }
                            else:
                                print("  ⚠️  No user input handler available, continuing...")
                        
                        # Save to memory
                        if self.context.memory:
                            self.context.memory.add_tool_output(
                                tool_name="solve_sandbox",
                                tool_args={"plan": plan},
                                tool_result={"result": result},
                                success=True,
                                tags=["sandbox", f"step_{step}", "intermediate"]
                            )
                        
                        # Extract new input for next step
                        parts = result.split("FURTHER_PROCESSING_REQUIRED:", 1)
                        if len(parts) > 1:
                            new_info = parts[1].strip()
                            self.context.user_input = f"Original Query: {original_query}\n\nAdditional Information to Process:\n{new_info}"
                            print(f"  Updated input: {self.context.user_input[:100]}...")
                        
                        # Break inner loop, continue to next step
                        break
                    
                    elif result.startswith("Execution error:"):
                        # Execution failed
                        print(f"  ✗ {result}")
                        lifelines_left -= 1
                        
                        if lifelines_left > 0:
                            print(f"  Retrying with {lifelines_left} lifelines left...")
                            continue
                        else:
                            print(f"  ⚠️  No lifelines left for step {step}")
                            
                            # Prompt user for help before giving up on this step
                            if self.context.user_input_handler:
                                print(f"\n  🤔 Step {step} failed after {self.max_lifelines} attempts")
                                print("  🚨 Asking for human guidance...")
                                
                                user_guidance = await self.context.user_input_handler(
                                    tool_name=f"step_{step}_failure",
                                    arguments={"plan": plan[:200]},
                                    error=f"Step {step} exhausted all {self.max_lifelines} lifelines. Error: {result[:200]}",
                                    attempt=self.max_lifelines
                                )
                                
                                if user_guidance and user_guidance.lower() not in ['abort', 'exit', 'quit']:
                                    print(f"  💡 User guidance: {user_guidance}")
                                    # Give one more chance with user guidance
                                    print(f"  🔄 Retrying step {step} with user guidance...")
                                    self.context.user_input = f"Original Query: {original_query}\n\nUser Guidance for Step {step}: {user_guidance}\n\nPlease try again with this guidance."
                                    lifelines_left = 1  # Give one more lifeline with user input
                                    continue
                                else:
                                    print("  🛑 User aborted")
                                    return {
                                        "result": f"User aborted after step {step} failed",
                                        "success": False,
                                        "steps_used": step
                                    }
                            
                            # Save failed attempt
                            if self.context.memory:
                                self.context.memory.add_tool_output(
                                    tool_name="solve_sandbox",
                                    tool_args={"plan": plan},
                                    tool_result={"result": result},
                                    success=False,
                                    tags=["sandbox", f"step_{step}", "error"]
                                )
                            break

                    else:
                        # Unexpected result format
                        print(f"  ✗ Unexpected result format: {result[:100]}...")
                        lifelines_left -= 1
                        
                        if lifelines_left > 0:
                            print(f"  Retrying with {lifelines_left} lifelines left...")
                            continue
                        else:
                            print(f"  ⚠️  No lifelines left for step {step}")
                            
                            # Prompt user for help before giving up on this step
                            if self.context.user_input_handler:
                                print(f"\n  🤔 Step {step} failed after {self.max_lifelines} attempts")
                                print("  🚨 Asking for human guidance...")
                                
                                user_guidance = await self.context.user_input_handler(
                                    tool_name=f"step_{step}_unexpected_format",
                                    arguments={"plan": plan[:200]},
                                    error=f"Step {step} returned unexpected format after {self.max_lifelines} attempts. Result: {result[:200]}",
                                    attempt=self.max_lifelines
                                )
                                
                                if user_guidance and user_guidance.lower() not in ['abort', 'exit', 'quit']:
                                    print(f"  💡 User guidance: {user_guidance}")
                                    # Give one more chance with user guidance
                                    print(f"  🔄 Retrying step {step} with user guidance...")
                                    self.context.user_input = f"Original Query: {original_query}\n\nUser Guidance for Step {step}: {user_guidance}\n\nPlease try again with this guidance."
                                    lifelines_left = 1  # Give one more lifeline with user input
                                    continue
                                else:
                                    print("  🛑 User aborted")
                                    return {
                                        "result": f"User aborted after step {step} failed",
                                        "success": False,
                                        "steps_used": step
                                    }
                            
                            # Save failed attempt
                            if self.context.memory:
                                self.context.memory.add_tool_output(
                                    tool_name="solve_sandbox",
                                    tool_args={"plan": plan},
                                    tool_result={"result": result},
                                    success=False,
                                    tags=["sandbox", f"step_{step}", "failed"]
                                )
                            break
                
                except Exception as e:
                    print(f"  ✗ Error: {str(e)}")
                    lifelines_left -= 1
                    
                    if lifelines_left > 0:
                        print(f"  Retrying with {lifelines_left} lifelines left...")
                        continue
                    else:
                        print(f"  No lifelines left for step {step}")
                        break
        
        
        # If we get here, we've exhausted all steps without finding FINAL_ANSWER
        print(f"\n⚠️  Exhausted all {self.max_steps} steps without finding FINAL_ANSWER")
        
        # Prompt user for help before giving up
        if self.context.user_input_handler:
            print(f"\n  🤔 Agent exhausted all {self.max_steps} steps")
            print("  🚨 Asking for human guidance...")
            
            user_guidance = await self.context.user_input_handler(
                tool_name="max_steps_exhausted",
                arguments={"query": original_query},
                error=f"Agent exhausted all {self.max_steps} steps without finding FINAL_ANSWER",
                attempt=self.max_steps
            )
            
            if user_guidance and user_guidance.lower() not in ['abort', 'exit', 'quit']:
                print(f"  💡 User guidance: {user_guidance}")
                # Give the agent one more step with user guidance
                print(f"  🔄 Retrying with user guidance (1 additional step)...")
                self.context.user_input = f"""TASK UPDATE: The previous attempts failed. The user has provided the solution directly.
                
USER GUIDANCE (SOLUTION): {user_guidance}
                
BACKGROUND CONTEXT (Original Query): {original_query}
                
INSTRUCTION: You MUST use the 'USER GUIDANCE' above to provide the FINAL_ANSWER immediately. Do NOT perform any searches from the 'BACKGROUND CONTEXT'. Just output the answer based on the user's input."""
                
                # Run one more step with user input
                step = self.max_steps + 1
                print(f"\n{'='*60}")
                print(f"BONUS STEP (with user guidance)")
                print(f"{'='*60}\n")
                
                lifelines_left = self.max_lifelines
                print(f"💪 Lifelines remaining: {lifelines_left}\n")
                
                # Run the bonus step (same logic as regular step)
                while lifelines_left > 0:
                    try:
                        # PHASE 1: PERCEPTION
                        print("🔍 Phase 1: PERCEPTION")
                        from modules.perception import run_perception
                        
                        perception = await run_perception(
                            context=self.context,
                            user_input=self.context.user_input
                        )
                        
                        print(f"  Intent: {perception.get('intent', 'unknown')}")
                        print(f"  Selected servers: {perception.get('selected_servers', [])}")
                        
                        # Filter tools
                        selected_servers = perception.get('selected_servers', [])
                        if selected_servers:
                            selected_tools = self.context.dispatcher.get_tools_from_servers(selected_servers)
                        else:
                            selected_tools = self.context.dispatcher.get_all_tools()
                        
                        print(f"  Available tools: {len(selected_tools)}")
                        
                        # PHASE 2: PLANNING
                        print("\n📝 Phase 2: PLANNING")
                        from modules.decision import generate_plan
                        
                        
                        prompt_path = select_decision_prompt_path(
                            planning_mode=self.context.agent_profile.strategy.planning_mode,
                            exploration_mode=self.context.agent_profile.strategy.exploration_mode
                        )
                        
                        print(f"  Strategy: {self.context.agent_profile.strategy.planning_mode}")
                        print(f"  Prompt: {prompt_path}")
                        
                        plan = await generate_plan(
                            user_input=self.context.user_input,
                            perception=perception,
                            memory_items=self.context.memory.get_session_items() if self.context.memory else [],
                            tool_descriptions=selected_tools,
                            prompt_path=prompt_path,
                            step_num=step,
                            max_steps=self.max_steps,
                            context=self.context
                        )

                        
                        # PHASE 3: EXECUTION
                        print("\n⚙️  Phase 3: EXECUTION")
                        from modules.action import run_python_sandbox
                        
                        result = await run_python_sandbox(
                            plan=plan,
                            dispatcher=self.context.dispatcher,
                            agent_profile=self.context.agent_profile,
                            user_input_handler=self.context.user_input_handler,
                            cache_manager=self.context.cache_manager,
                            heuristics_engine=self.context.heuristics_engine
                        )
                        
                        print(f"  Execution result: {result[:200]}...")
                        
                        # PHASE 4: EVALUATION
                        print("\n🎯 Phase 4: EVALUATION")
                        
                        # Check for FINAL_ANSWER
                        if "FINAL_ANSWER:" in result:
                            print("  ✓ Found FINAL_ANSWER with user guidance")
                            return {
                                "result": result,
                                "success": True,
                                "steps_used": step
                            }
                        else:
                            print("  ✗ Still no FINAL_ANSWER even with user guidance")
                            break
                            
                    except Exception as e:
                        print(f"  ✗ Error in bonus step: {str(e)}")
                        break
            else:
                print("  🛑 User aborted")
        
        # Return failure
        return {
            "result": "FURTHER_PROCESSING_REQUIRED: Unable to complete task within maximum steps",
            "success": False,
            "steps_used": self.max_steps
        }
