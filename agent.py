"""
AI Agent System - Main Entry Point

Cortex-R: Autonomous AI agent with multi-step reasoning and tool orchestration
"""

import asyncio
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from core.context import AgentContext, AgentProfile, generate_session_id
from core.session import MultiMCP
from core.loop import AgentLoop
from modules.memory import MemoryManager


async def summarize_final_answer(answer: str, user_question: str, agent_profile: AgentProfile) -> str:
    """
    Generate a 2-3 line summary that directly answers the user's question
    
    Args:
        answer: The full final answer text
        user_question: The original user question/query
        agent_profile: Agent profile with LLM configuration
        
    Returns:
        A concise 2-3 line summary that answers the question
    """
    from modules.model_manager import ModelManager
    
    prompt = f"""Given the user's question and the detailed answer below, provide a concise 2-3 line summary that directly answers the user's question.

User's Question:
{user_question}

Detailed Answer:
{answer}

Concise Answer (2-3 lines that directly answer the question):"""
    
    mm = ModelManager(agent_profile.llm.__dict__)
    
    summary = await mm.generate_text(
        prompt=prompt,
        temperature=0.3  # Lower temperature for more focused summaries
    )
    
    return summary.strip()


async def handle_tool_failure_input(tool_name: str, arguments: dict, error: str, attempt: int) -> str:
    """
    Handle user input when a tool call fails after multiple attempts
    
    Args:
        tool_name: Name of the tool that failed
        arguments: Arguments that were passed to the tool
        error: Error message from the failure
        attempt: Number of attempts made so far
        
    Returns:
        User's guidance string, or None to abort
    """
    print(f"\n{'='*60}")
    print(f"🚨 HUMAN INPUT REQUIRED")
    print(f"{'='*60}")
    print(f"\nTool '{tool_name}' has failed after {attempt} attempts.")
    print(f"\nError: {error}")
    print(f"\nArguments used: {arguments}")
    print(f"\nPlease provide guidance to help resolve this issue.")
    print(f"You can:")
    print(f"  - Provide suggestions or corrections")
    print(f"  - Type 'abort' to stop trying")
    print(f"{'='*60}\n")
    
    try:
        user_guidance = input("Your guidance → ").strip()
        return user_guidance if user_guidance else None
    except (EOFError, KeyboardInterrupt):
        return None


async def main():
    """Main entry point for the AI agent system"""
    
    print("=" * 60)
    print("🤖 Cortex-R AI Agent System")
    print("=" * 60)
    print()
    
    # Load agent profile
    print("📋 Loading configuration...")
    agent_profile = AgentProfile.from_yaml("config/profiles.yaml")
    print(f"   Agent: {agent_profile.name} ({agent_profile.id})")
    print(f"   Strategy: {agent_profile.strategy.planning_mode}")
    print(f"   Max steps: {agent_profile.strategy.max_steps}")
    print()
    
    # Initialize MCP servers
    print("🔌 Initializing MCP servers...")
    server_configs = []
    for server in agent_profile.mcp_servers:
        server_configs.append({
            'id': server.id,
            'name': server.name,
            'description': server.description,
            'command': server.command,
            'args': server.args
        })
    
    multi_mcp = MultiMCP(server_configs)
    await multi_mcp.initialize()
    
    



    
    # Build MCP server descriptions for perception
    mcp_server_descriptions = [
        {
            'id': server.id,
            'name': server.name,
            'description': server.description
        }
        for server in agent_profile.mcp_servers
    ]
    
    # Session management
    current_session = None
    
    print("✅ System ready!")
    print()
    print("Commands:")
    print("  - Type your query to get started")
    print("  - Type 'new' to start a new session")
    print("  - Type 'exit' to quit")
    print()
    
    # Main interaction loop
    while True:
        try:
            # Get user input
            try:
                user_input = input("\n💭 What do you want to solve today? → ").strip()
            except EOFError:
                print("\n👋 Input stream closed. Goodbye!")
                break
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() in ['exit', 'quit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            if user_input.lower() == 'new':
                current_session = None
                print("🔄 Starting new session...")
                continue
            
            # Create or reuse session
            if current_session is None:
                current_session = generate_session_id()
                print(f"📝 Session: {current_session}")
            
            # Initialize cache manager (shared across queries in this session)
            from modules.cache import CacheManager
            cache_manager = CacheManager(
                config=agent_profile.cache.__dict__,
                cache_dir="memory/cache"
            )
            
            # Initialize heuristics engine
            from modules.heuristics import HeuristicsEngine
            heuristics_engine = HeuristicsEngine(
                config=agent_profile.heuristics.__dict__
            )
            
            # Process query through heuristics
            processed_query, query_metadata, heuristic_results = await heuristics_engine.process_query(user_input)
            
            # Display heuristic results
            for result in heuristic_results:
                if result.status != "passed":
                    print(f"  ⚠️ Heuristic: {result.message}")
            
            if processed_query != user_input:
                print(f"  🔄 Query modified: {processed_query}")
                user_input = processed_query
            
            # Create memory manager with enhanced configuration
            memory = MemoryManager(
                session_id=current_session,
                max_items=agent_profile.memory.max_items,
                context_window=agent_profile.memory.context_window,
                compression_enabled=agent_profile.memory.compression_enabled,
                compression_threshold=agent_profile.memory.compression_threshold,
                deduplication=agent_profile.memory.deduplication
            )
            
            # Create agent context
            context = AgentContext(
                user_input=user_input,
                session_id=current_session,
                dispatcher=multi_mcp,
                agent_profile=agent_profile,
                memory=memory,
                mcp_server_descriptions=mcp_server_descriptions,
                cache_manager=cache_manager,
                heuristics_engine=heuristics_engine,
                user_input_handler=handle_tool_failure_input
            )
            
            # Run agent loop
            agent = AgentLoop(context)
            result = await agent.run()
            
            # Display result
            print("\n" + "=" * 60)
            if result.get('success'):
                answer = result['result']
                
                # Extract final answer
                if "FINAL_ANSWER:" in answer:
                    final = answer.split("FINAL_ANSWER:", 1)[1].strip()
                    
                    # Validate result through heuristics
                    _, validation_results = await heuristics_engine.validate_result(
                        final, 
                        context={'tool_outputs': []}  # Ideally populate with actual tool outputs
                    )
                    
                    # Display validation results
                    for res in validation_results:
                        if res.status != "passed":
                            print(f"  ⚠️ Result Heuristic: {res.message}")
                    
                    # Generate summary
                    print("💡 Generating summary...")
                    summary = await summarize_final_answer(final, user_input, agent_profile)
                    
                    print(f"\n📝 Summary:\n{summary}")
                    print(f"\n📄 Full Answer:\n{final}")
                else:
                    print(f"📄 Result:\n{answer}")
            else:
                print(f"⚠️  Could not complete task:")
                print(f"   {result.get('result', 'Unknown error')}")
            
            # Display statistics
            print("\n" + "-" * 60)
            print("📊 Statistics:")
            
            # Cache stats
            cache_stats = cache_manager.get_all_stats()
            if cache_stats:
                print("\n  Cache Performance:")
                for cache_name, stats in cache_stats.items():
                    print(f"    {cache_name}:")
                    print(f"      Hit rate: {stats.get('hit_rate', 'N/A')}")
                    print(f"      Size: {stats.get('size', 0)}/{stats.get('max_size', 0)}")
            
            # Memory stats
            memory_stats = memory.get_stats()
            print(f"\n  Memory:")
            print(f"    Active items: {memory_stats.get('active_items', 0)}")
            print(f"    Duplicates skipped: {memory_stats.get('duplicates_skipped', 0)}")
            print(f"    Items evicted: {memory_stats.get('items_evicted', 0)}")
            
            # Heuristics stats
            heuristics_stats = heuristics_engine.get_stats()
            if heuristics_stats.get('enabled'):
                print(f"\n  Heuristics:")
                print(f"    Active retries: {heuristics_stats.get('active_retries', 0)}")
            
            print("=" * 60)
            
            # Save cache to disk
            cache_manager.save_all()
        
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!")
            break
        
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
