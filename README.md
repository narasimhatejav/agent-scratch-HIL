# AI Agent System

## Architecture Overview

This system implements an autonomous AI agent with multi-step reasoning, tool orchestration, and a robust cognitive cycle.

![Agent Architecture](image.png)

## Core Components

### 1. Agent Entry Point (`agent.py`)
The main entry point that initializes the system, loads configurations, and starts the interactive session.

### 2. Core System
- **AgentContext**: The central state container holding the user input, session ID, memory, and tool definitions.
- **AgentLoop**: The main execution loop that drives the cognitive process through four phases: Perception, Planning, Execution, and Evaluation.
- **Memory Manager**: Manages conversation history and context.
- **Cache Manager**: Caches tool results and LLM responses for efficiency.
- **Heuristics Engine**: Validates inputs and outputs to ensure quality and safety.
- **MultiMCP Dispatcher**: Routes tool calls to the appropriate Model Context Protocol (MCP) servers.

### 3. Modules
- **Perception**: Analyzes user intent and selects relevant MCP servers.
- **Decision (Planning)**: Generates a step-by-step plan using an LLM (Gemini/Ollama).
- **Action (Execution)**: Executes the generated plan, often involving running code in a Python sandbox.
- **Evaluation**: Checks if the result answers the user's question or if further processing is needed.

### 4. MCP Servers
The agent utilizes multiple MCP servers to extend its capabilities:
- **Server 1 (Math)**: Provides mathematical tools (Add, Subtract, Sin, Cos, etc.).
- **Server 2 (Docs/RAG)**: Handles document processing, PDF extraction, and web content.
- **Server 3 (Search)**: Enables web search capabilities (DuckDuckGo).

## Agent Flow

1. **User Query**: The user submits a query.
2. **Perception**: The agent analyzes the query to understand intent and select tools.
3. **Planning**: A plan is generated to solve the problem.
4. **Execution**: The plan is executed, potentially calling various tools.
5. **Evaluation**: The result is evaluated. If successful, a final answer is returned. If not, the agent retries or asks for human guidance.

## Memory Management

The system features an enhanced session memory manager (`modules/memory.py`) designed for long-running interactions:

- **Session Persistence**: Stores memory in a structured directory format (`memory/YYYY/MM/DD/session-{id}`).
- **LRU Cache**: Manages active items with a configurable limit to prevent memory bloat.
- **Context Window**: Prioritizes the most recent items for immediate context.
- **Compression**: Automatically summarizes older items when the limit is reached to retain key information without consuming full slots.
- **Deduplication**: Uses semantic hashing to prevent duplicate tool outputs from cluttering the context.
- **Smart Retrieval**: Retrieves relevant past interactions based on the current query.

## Heuristics Engine

The Heuristics Engine (`modules/heuristics`) acts as a safety and optimization layer, applying rules to inputs, outputs, and tool usage.

### Query Heuristics
Applied to user queries before processing:
- **QueryLengthFilter**: Prevents overly long or complex queries.
- **PIIRedaction**: Automatically detects and masks sensitive information (SSN, Credit Cards, Emails, Phone).
- **QueryDeduplication**: Detects and handles duplicate or highly similar queries.
- **AmbiguityDetection**: Flags vague queries that may require clarification.
- **QueryIntentClassification**: Classifies the intent (Search, Calculation, Summarization, etc.) to guide routing.

### Result Heuristics
Applied to the final answer before showing it to the user:
- **ConfidenceThreshold**: Filters out results with low confidence scores or excessive hedging.
- **HallucinationDetection**: Checks for ungrounded claims by verifying them against tool outputs.

### Tool Heuristics
Optimizes tool selection and execution:
- **ToolAffinityScoring**: Prefers tools that have historically succeeded for specific query intents.
- **TimeBasedPrioritization**: Prioritizes faster tools for simple queries to improve response time.
- **RateLimitOptimization**: Tracks usage to prevent excessive API calls and manage costs (Session/Step limits).
