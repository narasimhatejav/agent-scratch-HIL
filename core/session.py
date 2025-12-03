"""
MCP Session Management

This module handles multi-server MCP orchestration:
- MCP: Single server wrapper with connection and tool execution
- MultiMCP: Multi-server orchestration with unified tool catalog
- Stateless connections: Fresh stdio session per tool call for reliability
"""

import asyncio
import json
from typing import Dict, List, Any, Optional
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class MCP:
    """Wrapper for a single MCP server connection"""
    
    def __init__(self, server_config: Dict[str, Any]):
        """
        Initialize MCP server wrapper
        
        Args:
            server_config: Dictionary with server configuration
                - command: Command to run (e.g., "python")
                - args: Arguments list (e.g., ["mcp_server_1.py"])
                - env: Optional environment variables
        """
        self.server_config = server_config
        self.server_params = StdioServerParameters(
            command=server_config['command'],
            args=server_config['args'],
            env=server_config.get('env')
        )
    
    async def connect(self):
        """Establish connection to MCP server"""
        return stdio_client(self.server_params)
    
    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """
        Execute a tool call on this MCP server
        
        Args:
            tool_name: Name of the tool to call
            arguments: Tool arguments as dictionary
            
        Returns:
            Tool execution result
        """
        async with stdio_client(self.server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)
                return result


class MultiMCP:
    """
    Multi-server MCP orchestration with unified tool catalog
    
    Manages multiple MCP servers and provides:
    - Unified tool catalog aggregated from all servers
    - Tool-to-server routing
    - Stateless connections (fresh session per call)
    """
    
    def __init__(self, server_configs: List[Dict[str, Any]]):
        """
        Initialize multi-server MCP manager
        
        Args:
            server_configs: List of server configuration dictionaries
        """
        self.server_configs = server_configs
        self.tool_map: Dict[str, Dict[str, Any]] = {}  # tool_name -> {config, server_id}
        self.server_tools: Dict[str, List[Any]] = {}   # server_id -> list of tools
        self.clients: Dict[str, MCP] = {}              # server_id -> MCP instance
        self.all_tools: List[Any] = []                 # All tools from all servers
    
    async def initialize(self):
        """
        Connect to all MCP servers and build unified tool catalog
        
        Process:
        1. Connect to each configured server
        2. List available tools from each server
        3. Build tool_map (tool_name -> server)
        4. Build server_tools (server_id -> tools)
        """
        print("🔌 Initializing MCP servers...")
        
        for config in self.server_configs:
            server_id = config['id']
            print(f"  Connecting to {config['name']}...")
            
            # Create MCP client for this server
            client = MCP(config)
            self.clients[server_id] = client
            
            # Connect and list tools
            try:
                async with stdio_client(client.server_params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        
                        # List all tools from this server
                        tools_result = await session.list_tools()
                        tools = tools_result.tools if hasattr(tools_result, 'tools') else []
                        
                        # Store tools for this server
                        self.server_tools[server_id] = tools
                        self.all_tools.extend(tools)
                        
                        # Map each tool to its server
                        for tool in tools:
                            self.tool_map[tool.name] = {
                                'config': config,
                                'server_id': server_id,
                                'tool': tool
                            }
                        
                        print(f"    ✓ Found {len(tools)} tools")
            
            except Exception as e:
                print(f"    ✗ Error connecting to {server_id}: {e}")
        
        print(f"✅ Initialized {len(self.server_configs)} servers with {len(self.tool_map)} total tools\n")
    
    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """
        Route tool call to appropriate server (stateless connection)
        
        Args:
            tool_name: Name of the tool to call
            arguments: Tool arguments
            
        Returns:
            Tool execution result
            
        Raises:
            ValueError: If tool not found in catalog
        """
        # Lookup which server has this tool
        if tool_name not in self.tool_map:
            raise ValueError(f"Tool '{tool_name}' not found in catalog. Available tools: {list(self.tool_map.keys())}")
        
        entry = self.tool_map[tool_name]
        server_config = entry['config']
        
        # Create fresh connection for this call (stateless)
        server_params = StdioServerParameters(
            command=server_config['command'],
            args=server_config['args'],
            env=server_config.get('env')
        )
        
        # Execute tool call
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)
                return result
    
    def get_tools_from_servers(self, server_ids: List[str]) -> List[Any]:
        """
        Filter tools by server IDs
        
        Args:
            server_ids: List of server IDs to include
            
        Returns:
            List of tools from specified servers
        """
        filtered_tools = []
        for server_id in server_ids:
            if server_id in self.server_tools:
                filtered_tools.extend(self.server_tools[server_id])
        return filtered_tools
    
    def get_all_tools(self) -> List[Any]:
        """Get all tools from all servers"""
        return self.all_tools
    
    def get_tool_schemas(self, tools: Optional[List[Any]] = None) -> List[Dict[str, Any]]:
        """
        Convert tools to JSON schemas for LLM consumption
        
        Args:
            tools: Optional list of tools to convert (defaults to all tools)
            
        Returns:
            List of tool schemas as dictionaries
        """
        if tools is None:
            tools = self.all_tools
        
        schemas = []
        for tool in tools:
            schema = {
                'name': tool.name,
                'description': tool.description if hasattr(tool, 'description') else '',
                'inputSchema': tool.inputSchema if hasattr(tool, 'inputSchema') else {}
            }
            schemas.append(schema)
        
        return schemas
