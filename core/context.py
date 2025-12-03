"""
Agent Context and Configuration

This module defines the core data structures for agent state management:
- StrategyConfig: Planning and execution strategy settings
- MemoryConfig: Memory and storage configuration
- LLMConfig: Language model settings
- AgentProfile: Complete agent configuration loaded from YAML
- AgentContext: Runtime state container for agent execution
"""

import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
import yaml


@dataclass
class StrategyConfig:
    """Configuration for agent planning and execution strategy"""
    planning_mode: str = "conservative"  # conservative or exploratory
    exploration_mode: str = "parallel"   # parallel or sequential
    max_steps: int = 3                   # Maximum reasoning iterations
    max_lifelines_per_step: int = 3      # Retry attempts per step
    memory_fallback: bool = True         # Use conversation history when stuck


@dataclass
class HeuristicsConfig:
    """Configuration for heuristics engine"""
    enabled: bool = True
    query_analysis: bool = True
    adaptive_retry: bool = True
    failure_detection: bool = True
    min_retry_delay: float = 1.0
    max_retry_delay: float = 10.0
    
    # New heuristic configurations
    query_length: Dict[str, Any] = field(default_factory=dict)
    pii_redaction: Dict[str, Any] = field(default_factory=dict)
    deduplication: Dict[str, Any] = field(default_factory=dict)
    ambiguity: Dict[str, Any] = field(default_factory=dict)
    tool_affinity: Dict[str, Any] = field(default_factory=dict)
    time_prioritization: Dict[str, Any] = field(default_factory=dict)
    rate_limit: Dict[str, Any] = field(default_factory=dict)
    confidence: Dict[str, Any] = field(default_factory=dict)
    hallucination: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CacheConfig:
    """Configuration for caching system"""
    enabled: bool = True
    tool_cache: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'max_size': 1000,
        'ttl': 3600,
        'persist': True
    })
    llm_cache: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'max_size': 500,
        'ttl': 7200,
        'persist': True
    })
    embedding_cache: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'max_size': 2000,
        'ttl': 86400,
        'persist': True
    })


@dataclass
class MemoryConfig:
    """Configuration for memory and storage"""
    memory_service: bool = True
    storage_type: str = "date-based"
    max_items: int = 100
    context_window: int = 20
    compression_enabled: bool = True
    compression_threshold: int = 50
    deduplication: bool = True
    vector_search: bool = False
    similarity_threshold: float = 0.75
    top_k_results: int = 3


@dataclass
class LLMConfig:
    """Configuration for language models"""
    text_generation: str = "gemini"      # gemini or ollama
    ollama_model: str = "gemma"          # Model to use with Ollama
    embedding: str = "nomic"             # Embedding model
    temperature: float = 0.3             # Default temperature
    perception_temperature: float = 0.1  # Temperature for structured output


@dataclass
class MCPServerConfig:
    """Configuration for a single MCP server"""
    id: str
    name: str
    description: str
    script: str
    command: str
    args: List[str]


@dataclass
class AgentProfile:
    """Complete agent configuration profile"""
    name: str
    id: str
    description: str
    strategy: StrategyConfig
    heuristics: HeuristicsConfig
    cache: CacheConfig
    memory: MemoryConfig
    llm: LLMConfig
    mcp_servers: List[MCPServerConfig]
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'AgentProfile':
        """Load agent profile from YAML configuration file"""
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Parse strategy config
        strategy = StrategyConfig(**config['strategy'])
        
        # Parse heuristics config
        heuristics = HeuristicsConfig(**config.get('heuristics', {}))
        
        # Parse cache config
        cache_data = config.get('cache', {})
        cache = CacheConfig(
            enabled=cache_data.get('enabled', True),
            tool_cache=cache_data.get('tool_cache', {}),
            llm_cache=cache_data.get('llm_cache', {}),
            embedding_cache=cache_data.get('embedding_cache', {})
        )
        
        # Parse memory config
        memory = MemoryConfig(**config['memory'])
        
        # Parse LLM config
        llm = LLMConfig(**config['llm'])
        
        # Parse MCP servers
        mcp_servers = [MCPServerConfig(**server) for server in config['mcp_servers']]
        
        return cls(
            name=config['agent']['name'],
            id=config['agent']['id'],
            description=config['agent']['description'],
            strategy=strategy,
            heuristics=heuristics,
            cache=cache,
            memory=memory,
            llm=llm,
            mcp_servers=mcp_servers
        )


def generate_session_id() -> str:
    """
    Generate a unique session ID with timestamp and UUID
    Format: YYYY/MM/DD/session-{timestamp}-{uuid}
    Example: 2025/11/26/session-20251126_190630-abc123
    """
    now = datetime.now()
    date_path = now.strftime("%Y/%m/%d")
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    unique_id = str(uuid.uuid4())[:8]
    
    return f"{date_path}/session-{timestamp}-{unique_id}"


@dataclass
class AgentContext:
    """
    Central state container for agent execution
    
    Contains all necessary state and dependencies for the agent to operate:
    - User input and session tracking
    - MCP dispatcher for tool execution
    - Agent profile with configuration
    - Memory manager for conversation history
    - MCP server descriptions for perception
    - User input handler for human-in-the-loop on tool failures
    """
    user_input: str
    session_id: Optional[str] = None
    step: int = 0
    dispatcher: Optional[Any] = None  # MultiMCP instance
    agent_profile: Optional[AgentProfile] = None
    memory: Optional[Any] = None  # MemoryManager instance
    mcp_server_descriptions: Optional[List[Dict[str, str]]] = None
    heuristics_engine: Optional[Any] = None  # HeuristicsEngine instance
    cache_manager: Optional[Any] = None  # CacheManager instance
    relevant_history: List[Dict[str, Any]] = field(default_factory=list)
    user_input_handler: Optional[Any] = None  # Callback for human-in-the-loop
    
    def __post_init__(self):
        """Initialize session ID if not provided"""
        if self.session_id is None:
            self.session_id = generate_session_id()
