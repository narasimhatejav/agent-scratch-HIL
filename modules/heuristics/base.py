"""
Base Infrastructure for Heuristics System

Provides:
- BaseHeuristic abstract class
- HeuristicPipeline for sequential execution
- HeuristicStatus enum
- HeuristicResult model
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field


class HeuristicStatus(Enum):
    """Status of heuristic check"""
    PASSED = "passed"
    FAILED = "failed"
    MODIFIED = "modified"
    WARNING = "warning"


@dataclass
class HeuristicResult:
    """Result from a heuristic check"""
    status: HeuristicStatus
    modified_input: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    message: str = ""
    
    def __str__(self) -> str:
        return f"[{self.status.value.upper()}] {self.message}"


class BaseHeuristic(ABC):
    """
    Abstract base class for all heuristics
    
    Features:
    - Enable/disable functionality
    - Configuration management
    - Statistics tracking
    - Async execution with stats tracking
    """
    
    def __init__(self, enabled: bool = True, config: Optional[Dict[str, Any]] = None):
        """
        Initialize base heuristic
        
        Args:
            enabled: Whether this heuristic is enabled
            config: Configuration dictionary
        """
        self.enabled = enabled
        self.config = config or {}
        
        # Statistics
        self.stats = {
            'total_runs': 0,
            'passed': 0,
            'failed': 0,
            'modified': 0,
            'warnings': 0
        }
    
    @abstractmethod
    async def check(self, data: Any, context: Optional[Dict[str, Any]] = None) -> HeuristicResult:
        """
        Perform heuristic check
        
        Args:
            data: Input data to check
            context: Optional context information
            
        Returns:
            HeuristicResult with status and any modifications
        """
        pass
    
    async def execute(self, data: Any, context: Optional[Dict[str, Any]] = None) -> HeuristicResult:
        """
        Execute heuristic with stats tracking
        
        Args:
            data: Input data
            context: Optional context
            
        Returns:
            HeuristicResult
        """
        if not self.enabled:
            return HeuristicResult(
                status=HeuristicStatus.PASSED,
                modified_input=data,
                message="Heuristic disabled"
            )
        
        # Run check
        result = await self.check(data, context)
        
        # Update stats
        self.stats['total_runs'] += 1
        if result.status == HeuristicStatus.PASSED:
            self.stats['passed'] += 1
        elif result.status == HeuristicStatus.FAILED:
            self.stats['failed'] += 1
        elif result.status == HeuristicStatus.MODIFIED:
            self.stats['modified'] += 1
        elif result.status == HeuristicStatus.WARNING:
            self.stats['warnings'] += 1
        
        return result
    
    def get_stats(self) -> Dict[str, Any]:
        """Get execution statistics"""
        return self.stats.copy()
    
    def reset_stats(self):
        """Reset statistics"""
        self.stats = {
            'total_runs': 0,
            'passed': 0,
            'failed': 0,
            'modified': 0,
            'warnings': 0
        }
    
    def get_name(self) -> str:
        """Get heuristic name"""
        return self.__class__.__name__


class HeuristicPipeline:
    """
    Pipeline to run multiple heuristics in sequence
    
    Features:
    - Sequential execution
    - Data modification propagation
    - Optional stop-on-failure mode
    - Aggregate statistics
    """
    
    def __init__(self, heuristics: Optional[List[BaseHeuristic]] = None, stop_on_failure: bool = False):
        """
        Initialize pipeline
        
        Args:
            heuristics: List of heuristics to run
            stop_on_failure: Stop execution if any heuristic fails
        """
        self.heuristics: List[BaseHeuristic] = heuristics or []
        self.stop_on_failure = stop_on_failure
    
    def add_heuristic(self, heuristic: BaseHeuristic):
        """Add heuristic to pipeline"""
        self.heuristics.append(heuristic)
    
    async def run(self, data: Any, context: Optional[Dict[str, Any]] = None) -> Tuple[Any, List[HeuristicResult]]:
        """
        Execute all heuristics in sequence
        
        Args:
            data: Input data
            context: Optional context
            
        Returns:
            Tuple of (final_data, list_of_results)
        """
        current_data = data
        results = []
        
        for heuristic in self.heuristics:
            result = await heuristic.execute(current_data, context)
            results.append(result)
            
            # Propagate modifications
            if result.modified_input is not None:
                current_data = result.modified_input
            
            # Stop on failure if configured
            if self.stop_on_failure and result.status == HeuristicStatus.FAILED:
                break
        
        return current_data, results
    
    def get_all_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get statistics for all heuristics"""
        return {
            heuristic.get_name(): heuristic.get_stats()
            for heuristic in self.heuristics
        }
    
    def reset_all_stats(self):
        """Reset statistics for all heuristics"""
        for heuristic in self.heuristics:
            heuristic.reset_stats()
