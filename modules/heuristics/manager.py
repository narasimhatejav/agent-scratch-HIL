"""
Heuristics Manager - Orchestrates all heuristics

Provides unified interface for the agent system to access:
- Query heuristics
- Tool heuristics
- Result heuristics
"""

from typing import Any, Dict, List, Optional, Tuple
from modules.heuristics.base import HeuristicPipeline, HeuristicResult, HeuristicStatus
from modules.heuristics.query_heuristics import (
    QueryLengthFilter, PIIRedaction, QueryDeduplication, 
    AmbiguityDetection, QueryIntentClassification
)
from modules.heuristics.tool_heuristics import (
    ToolAffinityScoring, TimeBasedPrioritization, RateLimitOptimization
)
from modules.heuristics.result_heuristics import (
    ConfidenceThreshold, HallucinationDetection
)


class HeuristicsManager:
    """
    Central manager for all agent heuristics.
    
    Organizes heuristics into pipelines:
    1. Query Pipeline: Pre-processing user queries
    2. Tool Pipeline: Optimizing tool selection/usage
    3. Result Pipeline: Validating final results
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize heuristics manager
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.enabled = self.config.get('enabled', True)
        
        # Initialize pipelines
        self.query_pipeline = HeuristicPipeline(stop_on_failure=True)
        self.tool_pipeline = HeuristicPipeline(stop_on_failure=False)
        self.result_pipeline = HeuristicPipeline(stop_on_failure=False)
        
        if self.enabled:
            self._initialize_heuristics()
    
    def _initialize_heuristics(self):
        """Initialize and register all heuristics"""
        # Query Heuristics
        self.query_pipeline.add_heuristic(QueryLengthFilter(
            config=self.config.get('query_length', {})
        ))
        self.query_pipeline.add_heuristic(PIIRedaction(
            config=self.config.get('pii_redaction', {})
        ))
        self.query_pipeline.add_heuristic(QueryDeduplication(
            config=self.config.get('deduplication', {})
        ))
        self.query_pipeline.add_heuristic(AmbiguityDetection(
            config=self.config.get('ambiguity', {})
        ))
        self.query_pipeline.add_heuristic(QueryIntentClassification(
            config=self.config.get('intent', {})
        ))
        
        # Tool Heuristics
        self.tool_affinity = ToolAffinityScoring(
            config=self.config.get('tool_affinity', {})
        )
        self.time_prioritization = TimeBasedPrioritization(
            config=self.config.get('time_prioritization', {})
        )
        self.rate_limit = RateLimitOptimization(
            config=self.config.get('rate_limit', {})
        )
        
        # Note: Tool heuristics are often called individually rather than in a pipeline
        # because they apply to different stages (selection vs execution)
        
        # Result Heuristics
        self.result_pipeline.add_heuristic(ConfidenceThreshold(
            config=self.config.get('confidence', {})
        ))
        self.result_pipeline.add_heuristic(HallucinationDetection(
            config=self.config.get('hallucination', {})
        ))
    
    async def process_query(self, query: str) -> Tuple[str, Dict[str, Any], List[HeuristicResult]]:
        """
        Process a user query through heuristics
        
        Returns:
            Tuple of (processed_query, analysis_metadata, results)
        """
        if not self.enabled:
            return query, {}, []
            
        processed_query, results = await self.query_pipeline.run(query)
        
        # Aggregate metadata
        metadata = {}
        for result in results:
            if result.metadata:
                metadata.update(result.metadata)
                
        return processed_query, metadata, results
    
    async def optimize_tool_selection(self, tools: List[str], context: Dict[str, Any]) -> Tuple[List[str], List[HeuristicResult]]:
        """
        Optimize tool selection
        
        Args:
            tools: List of tool names
            context: Context (must include query_intent)
            
        Returns:
            Tuple of (optimized_tools, results)
        """
        if not self.enabled:
            return tools, []
            
        current_tools = tools
        results = []
        
        # Run affinity scoring
        res1 = await self.tool_affinity.execute(current_tools, context)
        results.append(res1)
        if res1.modified_input:
            current_tools = res1.modified_input
            
        # Run time prioritization
        res2 = await self.time_prioritization.execute(current_tools, context)
        results.append(res2)
        if res2.modified_input:
            current_tools = res2.modified_input
            
        return current_tools, results
    
    async def check_tool_limits(self, tool_name: str, context: Dict[str, Any]) -> HeuristicResult:
        """Check if tool call is within limits"""
        if not self.enabled:
            return HeuristicResult(HeuristicStatus.PASSED, tool_name)
            
        return await self.rate_limit.execute(tool_name, context)
    
    def record_tool_usage(self, tool_name: str, context: Dict[str, Any], success: bool, latency_ms: float):
        """Record tool usage stats"""
        if not self.enabled:
            return
            
        query_intent = context.get('query_intent', 'general')
        step = context.get('step', 0)
        
        # Record for affinity scoring
        self.tool_affinity.record_tool_usage(query_intent, tool_name, success)
        
        # Record for time prioritization
        self.time_prioritization.record_tool_latency(tool_name, latency_ms)
        
        # Record for rate limiting
        self.rate_limit.record_tool_call(tool_name, step)
    
    async def validate_result(self, result: Any, context: Dict[str, Any]) -> Tuple[Any, List[HeuristicResult]]:
        """
        Validate final result
        
        Returns:
            Tuple of (result, validation_results)
        """
        if not self.enabled:
            return result, []
            
        return await self.result_pipeline.run(result, context)
    
    def get_all_stats(self) -> Dict[str, Any]:
        """Get statistics for all heuristics"""
        if not self.enabled:
            return {'enabled': False}
            
        stats = {
            'enabled': True,
            'query_heuristics': self.query_pipeline.get_all_stats(),
            'tool_heuristics': {
                'affinity': self.tool_affinity.get_stats(),
                'time': self.time_prioritization.get_stats(),
                'rate_limit': self.rate_limit.get_stats()
            },
            'result_heuristics': self.result_pipeline.get_all_stats()
        }
        
        return stats
