"""
Tool Heuristics - Applied to tool selection and usage

Includes:
1. ToolAffinityScoring - Prefers tools with high historical success rates
2. TimeBasedPrioritization - Deprioritizes slow tools for simple queries
3. RateLimitOptimization - Prevents excessive API calls and manages costs
"""

from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict
from modules.heuristics.base import BaseHeuristic, HeuristicResult, HeuristicStatus


class ToolAffinityScoring(BaseHeuristic):
    """Prefers tools with high historical success rates for specific query types"""
    
    def __init__(self, enabled: bool = True, config: Optional[Dict[str, Any]] = None):
        super().__init__(enabled, config)
        self.min_samples = self.config.get('min_samples', 3)
        self.success_threshold = self.config.get('success_threshold', 0.7)
        self.boost_factor = self.config.get('boost_factor', 1.5)
        
        # Track (query_intent, tool_name) -> (success_count, total_count)
        self.affinity_data: Dict[Tuple[str, str], Tuple[int, int]] = defaultdict(lambda: (0, 0))
    
    def record_tool_usage(self, query_intent: str, tool_name: str, success: bool):
        """
        Record tool execution result
        
        Args:
            query_intent: Intent of the query
            tool_name: Name of tool used
            success: Whether execution was successful
        """
        key = (query_intent, tool_name)
        success_count, total_count = self.affinity_data[key]
        
        if success:
            success_count += 1
        total_count += 1
        
        self.affinity_data[key] = (success_count, total_count)
    
    def get_affinity_score(self, query_intent: str, tool_name: str) -> float:
        """
        Get affinity score for tool/intent pair
        
        Args:
            query_intent: Intent of the query
            tool_name: Name of tool
            
        Returns:
            Affinity score (1.0 = neutral, >1.0 = boost, <1.0 = penalty)
        """
        key = (query_intent, tool_name)
        success_count, total_count = self.affinity_data.get(key, (0, 0))
        
        if total_count < self.min_samples:
            return 1.0  # Neutral score, insufficient data
        
        success_rate = success_count / total_count
        
        if success_rate >= self.success_threshold:
            return self.boost_factor
        else:
            return 0.5  # Penalty for low success rate
    
    async def check(self, data: Any, context: Optional[Dict[str, Any]] = None) -> HeuristicResult:
        """
        Re-rank tools based on affinity scores
        
        Args:
            data: List of tool names
            context: Must contain 'query_intent'
        """
        if not isinstance(data, list):
            return HeuristicResult(
                status=HeuristicStatus.PASSED,
                modified_input=data,
                message="Data is not a tool list"
            )
        
        if not context or 'query_intent' not in context:
            return HeuristicResult(
                status=HeuristicStatus.PASSED,
                modified_input=data,
                message="No query intent in context"
            )
        
        query_intent = context['query_intent']
        tools = data
        
        # Calculate scores for each tool
        tool_scores = []
        for tool in tools:
            score = self.get_affinity_score(query_intent, tool)
            tool_scores.append((tool, score))
        
        # Check if any re-ranking is needed
        has_boost = any(score > 1.0 for _, score in tool_scores)
        
        if not has_boost:
            return HeuristicResult(
                status=HeuristicStatus.PASSED,
                modified_input=tools,
                message="Insufficient data for affinity scoring"
            )
        
        # Re-rank tools by score (descending)
        ranked_tools = [tool for tool, _ in sorted(tool_scores, key=lambda x: x[1], reverse=True)]
        
        return HeuristicResult(
            status=HeuristicStatus.MODIFIED,
            modified_input=ranked_tools,
            metadata={'scores': dict(tool_scores)},
            message=f"Re-ranked {len(tools)} tools by affinity score"
        )


class TimeBasedPrioritization(BaseHeuristic):
    """Deprioritizes slow tools unless necessary for complex queries"""
    
    def __init__(self, enabled: bool = True, config: Optional[Dict[str, Any]] = None):
        super().__init__(enabled, config)
        self.slow_threshold_ms = self.config.get('slow_threshold_ms', 2000)
        self.fast_threshold_ms = self.config.get('fast_threshold_ms', 500)
        self.prefer_fast_for_simple = self.config.get('prefer_fast_for_simple', True)
        
        # Track tool_name -> list of latencies (rolling window)
        self.latency_data: Dict[str, List[float]] = defaultdict(list)
        self.window_size = 10  # Keep last 10 measurements
    
    def record_tool_latency(self, tool_name: str, latency_ms: float):
        """
        Record tool execution time
        
        Args:
            tool_name: Name of tool
            latency_ms: Execution time in milliseconds
        """
        latencies = self.latency_data[tool_name]
        latencies.append(latency_ms)
        
        # Keep only recent measurements
        if len(latencies) > self.window_size:
            latencies.pop(0)
    
    def get_avg_latency(self, tool_name: str) -> Optional[float]:
        """
        Get average latency for tool
        
        Args:
            tool_name: Name of tool
            
        Returns:
            Average latency in ms, or None if no data
        """
        latencies = self.latency_data.get(tool_name, [])
        if not latencies:
            return None
        return sum(latencies) / len(latencies)
    
    def _categorize_tool(self, tool_name: str) -> str:
        """Categorize tool as fast, normal, or slow"""
        avg_latency = self.get_avg_latency(tool_name)
        
        if avg_latency is None:
            return 'unknown'
        elif avg_latency < self.fast_threshold_ms:
            return 'fast'
        elif avg_latency > self.slow_threshold_ms:
            return 'slow'
        else:
            return 'normal'
    
    async def check(self, data: Any, context: Optional[Dict[str, Any]] = None) -> HeuristicResult:
        """
        Reorder tools by speed for simple queries
        
        Args:
            data: List of tool names
            context: Should contain 'query_complexity'
        """
        if not isinstance(data, list):
            return HeuristicResult(
                status=HeuristicStatus.PASSED,
                modified_input=data,
                message="Data is not a tool list"
            )
        
        tools = data
        
        # Check if we should prioritize fast tools
        is_simple_query = False
        if context and 'query_complexity' in context:
            is_simple_query = context['query_complexity'] == 'simple'
        
        if not self.prefer_fast_for_simple or not is_simple_query:
            return HeuristicResult(
                status=HeuristicStatus.PASSED,
                modified_input=tools,
                message="Not prioritizing by speed (complex query or disabled)"
            )
        
        # Categorize tools
        categorized = []
        for tool in tools:
            category = self._categorize_tool(tool)
            avg_latency = self.get_avg_latency(tool) or 0
            categorized.append((tool, category, avg_latency))
        
        # Check if we have any latency data
        if all(cat == 'unknown' for _, cat, _ in categorized):
            return HeuristicResult(
                status=HeuristicStatus.PASSED,
                modified_input=tools,
                message="No latency data available"
            )
        
        # Sort: fast first, then normal, then slow, then unknown
        category_order = {'fast': 0, 'normal': 1, 'slow': 2, 'unknown': 3}
        sorted_tools = sorted(categorized, key=lambda x: (category_order[x[1]], x[2]))
        
        reordered_tools = [tool for tool, _, _ in sorted_tools]
        
        if reordered_tools != tools:
            return HeuristicResult(
                status=HeuristicStatus.MODIFIED,
                modified_input=reordered_tools,
                metadata={'categories': {tool: cat for tool, cat, _ in categorized}},
                message=f"Prioritized fast tools for simple query"
            )
        
        return HeuristicResult(
            status=HeuristicStatus.PASSED,
            modified_input=tools,
            message="Tools already optimally ordered"
        )


class RateLimitOptimization(BaseHeuristic):
    """Prevents excessive API calls and manages costs"""
    
    def __init__(self, enabled: bool = True, config: Optional[Dict[str, Any]] = None):
        super().__init__(enabled, config)
        self.max_calls_per_session = self.config.get('max_calls_per_session', 10)
        self.max_calls_per_step = self.config.get('max_calls_per_step', 5)
        self.expensive_tool_limit = self.config.get('expensive_tool_limit', 3)
        self.expensive_tools = set(self.config.get('expensive_tools', []))
        
        # Track usage
        self.session_calls = 0
        self.step_calls = 0
        self.expensive_calls = 0
        self.current_step = 0
    
    def record_tool_call(self, tool_name: str, step: int):
        """
        Record a tool call
        
        Args:
            tool_name: Name of tool called
            step: Current step number
        """
        # Reset step counter if new step
        if step != self.current_step:
            self.current_step = step
            self.step_calls = 0
        
        self.session_calls += 1
        self.step_calls += 1
        
        if tool_name in self.expensive_tools:
            self.expensive_calls += 1
    
    def get_usage(self) -> Dict[str, Any]:
        """Get usage statistics for session"""
        return {
            'session_calls': self.session_calls,
            'step_calls': self.step_calls,
            'expensive_calls': self.expensive_calls,
            'session_limit': self.max_calls_per_session,
            'step_limit': self.max_calls_per_step,
            'expensive_limit': self.expensive_tool_limit
        }
    
    async def check(self, data: Any, context: Optional[Dict[str, Any]] = None) -> HeuristicResult:
        """
        Check if tool call is within limits
        
        Args:
            data: Tool name to call
            context: Should contain 'step' number
        """
        tool_name = str(data)
        step = context.get('step', 0) if context else 0
        
        # Update tracking
        if step != self.current_step:
            self.current_step = step
            self.step_calls = 0
        
        # Check session limit
        if self.session_calls >= self.max_calls_per_session:
            return HeuristicResult(
                status=HeuristicStatus.FAILED,
                metadata=self.get_usage(),
                message=f"Session limit exceeded ({self.session_calls}/{self.max_calls_per_session} calls)"
            )
        
        # Check step limit
        if self.step_calls >= self.max_calls_per_step:
            return HeuristicResult(
                status=HeuristicStatus.FAILED,
                metadata=self.get_usage(),
                message=f"Step limit exceeded ({self.step_calls}/{self.max_calls_per_step} calls)"
            )
        
        # Check expensive tool limit
        if tool_name in self.expensive_tools:
            if self.expensive_calls >= self.expensive_tool_limit:
                return HeuristicResult(
                    status=HeuristicStatus.FAILED,
                    metadata=self.get_usage(),
                    message=f"Expensive tool limit exceeded ({self.expensive_calls}/{self.expensive_tool_limit} calls)"
                )
            elif self.expensive_calls >= self.expensive_tool_limit - 1:
                return HeuristicResult(
                    status=HeuristicStatus.WARNING,
                    modified_input=tool_name,
                    metadata=self.get_usage(),
                    message=f"Approaching expensive tool limit ({self.expensive_calls + 1}/{self.expensive_tool_limit})"
                )
        
        return HeuristicResult(
            status=HeuristicStatus.PASSED,
            modified_input=tool_name,
            metadata=self.get_usage(),
            message=f"Within limits (session: {self.session_calls}/{self.max_calls_per_session}, step: {self.step_calls}/{self.max_calls_per_step})"
        )
