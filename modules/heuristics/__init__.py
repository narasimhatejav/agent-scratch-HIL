"""
Heuristics Module - Intelligent Decision-Making Patterns

Provides:
- Query complexity analysis
- Tool selection heuristics
- Failure pattern detection
- Adaptive retry strategies
- Server selection optimization

NOTE: This module is now a wrapper around the modular implementation in modules/heuristics/
"""

import time
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict

# Import from new modular structure
from modules.heuristics.manager import HeuristicsManager
from modules.heuristics.query_heuristics import QueryIntentClassification, QueryLengthFilter
from modules.heuristics.tool_heuristics import ToolAffinityScoring
from modules.heuristics.base import HeuristicStatus

# Re-export classes for backward compatibility
class QueryAnalyzer:
    """Analyze query complexity and requirements"""
    
    def __init__(self):
        self.manager = HeuristicsManager()
        # Cache for analysis results
        self.analysis_cache = {}
        
    def analyze(self, query: str) -> Dict[str, Any]:
        """Analyze query and return insights"""
        if query in self.analysis_cache:
            return self.analysis_cache[query]
            
        # Use new pipeline
        import asyncio
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
            
        if loop and loop.is_running():
            # We are in an async context, but this method is sync.
            # We can't await here. Ideally, this method should be async.
            # For now, we'll create a task if possible, but we need the result.
            # This is a tricky situation. 
            # If we are already in a loop, we can't use run_until_complete.
            # We'll have to use a separate thread or redesign this to be async.
            # Given this is a wrapper for backward compatibility, let's try a workaround.
            
            # Workaround: Use a separate thread to run the async code
            from concurrent.futures import ThreadPoolExecutor
            def run_async_in_thread():
                new_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(new_loop)
                try:
                    return new_loop.run_until_complete(self.manager.process_query(query))
                finally:
                    new_loop.close()
            
            with ThreadPoolExecutor() as executor:
                processed_query, metadata, results = executor.submit(run_async_in_thread).result()
        else:
            # No running loop, create one
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                processed_query, metadata, results = loop.run_until_complete(
                    self.manager.process_query(query)
                )
            finally:
                loop.close()
            
        # Map new metadata to old format for backward compatibility
        complexity = 'simple'
        if metadata.get('word_count', 0) > 20:
            complexity = 'complex'
        elif metadata.get('word_count', 0) > 10:
            complexity = 'medium'
            
        # Extract domains/intents
        domains = metadata.get('all_intents', ['general'])
        if not domains:
            domains = ['general']
            
        # Map intents to old domains
        mapped_domains = []
        for d in domains:
            if d == 'calculation': mapped_domains.append('math')
            elif d == 'search': mapped_domains.append('search')
            elif d == 'question': mapped_domains.append('general')
            else: mapped_domains.append(d)
        
        # Estimate steps
        steps = 1
        if complexity == 'medium': steps = 2
        if complexity == 'complex': steps = 3
        if len(mapped_domains) > 1: steps += 1
        
        analysis = {
            'complexity': complexity,
            'domains': mapped_domains,
            'estimated_steps': min(steps, 5),
            'capabilities': mapped_domains, # Approximation
            'query_length': len(query),
            'word_count': len(query.split()),
            'original_metadata': metadata
        }
        
        self.analysis_cache[query] = analysis
        return analysis


class ToolSelector:
    """Heuristic-based tool and server selection"""
    
    def __init__(self):
        self.manager = HeuristicsManager()
        self.selection_history = []
        
    def recommend_servers(self, query: str, query_analysis: Optional[Dict[str, Any]] = None) -> List[str]:
        """Recommend MCP servers based on query"""
        # Simple mapping based on domains
        domains = []
        if query_analysis:
            domains = query_analysis.get('domains', [])
        else:
            # Quick analysis if not provided
            analyzer = QueryAnalyzer()
            analysis = analyzer.analyze(query)
            domains = analysis.get('domains', [])
            
        recommended = set()
        for domain in domains:
            if domain == 'math': recommended.add('math')
            elif domain == 'search': recommended.add('websearch')
            elif domain == 'documents': recommended.add('documents')
            else: 
                recommended.add('websearch')
                recommended.add('documents')
                
        result = sorted(list(recommended))
        
        self.selection_history.append({
            'query': query,
            'recommended': result,
            'timestamp': time.time()
        })
        
        return result
        
    def get_selection_stats(self) -> Dict[str, Any]:
        """Get statistics on server selections"""
        if not self.selection_history:
            return {}
            
        server_counts = defaultdict(int)
        for selection in self.selection_history:
            for server in selection['recommended']:
                server_counts[server] += 1
                
        return {
            'total_selections': len(self.selection_history),
            'server_usage': dict(server_counts)
        }


class FailureDetector:
    """Detect and analyze failure patterns"""
    
    def __init__(self, window_size: int = 10):
        self.window_size = window_size
        self.failures = []
        self.failure_patterns = defaultdict(int)
        
    def record_failure(self, tool_name: str, error: str, context: Optional[Dict[str, Any]] = None):
        """Record a failure event"""
        failure = {
            'tool_name': tool_name,
            'error': error,
            'error_type': self._classify_error(error),
            'context': context or {},
            'timestamp': time.time()
        }
        
        self.failures.append(failure)
        if len(self.failures) > self.window_size:
            self.failures.pop(0)
            
        pattern_key = f"{tool_name}:{failure['error_type']}"
        self.failure_patterns[pattern_key] += 1
        
    def _classify_error(self, error: str) -> str:
        """Classify error type"""
        error_lower = error.lower()
        if 'timeout' in error_lower: return 'timeout'
        if 'rate limit' in error_lower: return 'rate_limit'
        if 'not found' in error_lower: return 'not_found'
        if 'network' in error_lower: return 'network'
        return 'unknown'
        
    def get_recent_patterns(self, limit: int = 5) -> List[Tuple[str, int]]:
        return sorted(self.failure_patterns.items(), key=lambda x: x[1], reverse=True)[:limit]
        
    def is_recurring_failure(self, tool_name: str, threshold: int = 3) -> bool:
        tool_failures = [f for f in self.failures if f['tool_name'] == tool_name]
        return len(tool_failures) >= threshold
        
    def suggest_action(self, tool_name: str, error_type: str) -> str:
        if error_type == 'rate_limit': return "Wait longer before retrying"
        if error_type == 'timeout': return "Increase timeout"
        return "Review error details"


class RetryStrategy:
    """Adaptive retry logic"""
    
    def __init__(self, min_delay: float = 1.0, max_delay: float = 10.0):
        self.min_delay = min_delay
        self.max_delay = max_delay
        self.retry_counts = defaultdict(int)
        
    def calculate_delay(self, tool_name: str, error_type: str) -> float:
        count = self.retry_counts[tool_name]
        delay = self.min_delay * (2 ** count)
        
        if error_type == 'rate_limit': delay *= 2
        
        self.retry_counts[tool_name] += 1
        return min(delay, self.max_delay)
        
    def reset(self, tool_name: str):
        if tool_name in self.retry_counts:
            del self.retry_counts[tool_name]
            
    def should_retry(self, tool_name: str, max_retries: int = 5) -> bool:
        return self.retry_counts[tool_name] < max_retries


class HeuristicsEngine:
    """Unified heuristics engine combining all components"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.enabled = self.config.get('enabled', True)
        
        # Use the new manager internally
        self.manager = HeuristicsManager(config)
        
        # Maintain old components for backward compatibility
        self.query_analyzer = QueryAnalyzer()
        self.tool_selector = ToolSelector()
        self.failure_detector = FailureDetector()
        self.retry_strategy = RetryStrategy()
        
    def analyze_query(self, query: str) -> Dict[str, Any]:
        return self.query_analyzer.analyze(query)
        
    def handle_failure(self, tool_name: str, error: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.failure_detector.record_failure(tool_name, error, context)
        error_type = self.failure_detector._classify_error(error)
        delay = self.retry_strategy.calculate_delay(tool_name, error_type)
        should_retry = self.retry_strategy.should_retry(tool_name)
        suggestion = self.failure_detector.suggest_action(tool_name, error_type)
        
        return {
            'should_retry': should_retry,
            'delay': delay,
            'error_type': error_type,
            'suggestion': suggestion,
            'is_recurring': self.failure_detector.is_recurring_failure(tool_name)
        }
        
    def record_success(self, tool_name: str):
        self.retry_strategy.reset(tool_name)
        # Also record in new manager
        self.manager.record_tool_usage(tool_name, {}, True, 0)
        
    async def process_query(self, query: str) -> Tuple[str, Dict[str, Any], List[Any]]:
        """Process query through heuristics pipeline"""
        return await self.manager.process_query(query)
        
    async def validate_result(self, result: Any, context: Dict[str, Any]) -> Tuple[Any, List[Any]]:
        """Validate result through heuristics pipeline"""
        return await self.manager.validate_result(result, context)
        
    def get_stats(self) -> Dict[str, Any]:
        if not self.enabled: return {'enabled': False}
        
        # Combine old and new stats
        stats = {
            'enabled': True,
            'query_analysis_cache_size': len(self.query_analyzer.analysis_cache),
            'tool_selection_stats': self.tool_selector.get_selection_stats(),
            'failure_patterns': self.failure_detector.get_recent_patterns(),
            'active_retries': len(self.retry_strategy.retry_counts),
            'advanced_stats': self.manager.get_all_stats()
        }
        return stats
