"""
Memory Management - Session Persistence with LRU Cache

Handles:
- Session-based storage with date hierarchy
- LRU cache with configurable limits
- Context window management
- Memory compression and summarization
- Semantic deduplication
- Smart retrieval of relevant items
"""

import json
import hashlib
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
from collections import OrderedDict


class MemoryManager:
    """
    Enhanced session memory manager with LRU cache and smart features
    
    Storage structure:
    memory/YYYY/MM/DD/session-{timestamp}-{uuid}/session_memory.json
    """
    
    def __init__(
        self,
        session_id: str,
        memory_dir: str = "memory",
        max_items: int = 100,
        context_window: int = 20,
        compression_enabled: bool = True,
        compression_threshold: int = 50,
        deduplication: bool = True
    ):
        """
        Initialize memory manager
        
        Args:
            session_id: Session ID (format: YYYY/MM/DD/session-{ts}-{uuid})
            memory_dir: Base memory directory
            max_items: Maximum items to keep (LRU eviction)
            context_window: Number of recent items to prioritize
            compression_enabled: Enable memory compression
            compression_threshold: Compress when items exceed this
            deduplication: Enable semantic deduplication
        """
        self.session_id = session_id
        self.memory_dir = Path(memory_dir)
        self.max_items = max_items
        self.context_window = context_window
        self.compression_enabled = compression_enabled
        self.compression_threshold = compression_threshold
        self.deduplication = deduplication
        
        # Create session directory
        self.session_path = self.memory_dir / session_id
        self.session_path.mkdir(parents=True, exist_ok=True)
        
        # Session file paths
        self.session_file = self.session_path / "session_memory.json"
        self.compressed_file = self.session_path / "compressed_memory.json"
        
        # In-memory items (LRU ordered)
        self.items: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        
        # Compressed/summarized old items
        self.compressed_items: List[Dict[str, Any]] = []
        
        # Statistics
        self.stats = {
            'total_added': 0,
            'duplicates_skipped': 0,
            'items_compressed': 0,
            'items_evicted': 0
        }
        
        # Load existing session if available
        if self.session_file.exists():
            self.load()
        if self.compressed_file.exists():
            self.load_compressed()
    
    def _generate_item_hash(self, item: Dict[str, Any]) -> str:
        """Generate hash for deduplication"""
        # Create hash from tool name, args, and result
        key_data = {
            'tool_name': item.get('tool_name'),
            'tool_args': item.get('tool_args'),
            'tool_result': str(item.get('tool_result', ''))[:200]  # First 200 chars
        }
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.sha256(key_str.encode()).hexdigest()
    
    def _is_duplicate(self, item_hash: str) -> bool:
        """Check if item is duplicate"""
        return item_hash in self.items
    
    def add_tool_output(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        tool_result: Any,
        success: bool = True,
        tags: Optional[List[str]] = None
    ):
        """
        Add tool execution result to memory with deduplication
        
        Args:
            tool_name: Name of tool executed
            tool_args: Tool arguments
            tool_result: Tool execution result
            success: Whether execution was successful
            tags: Optional tags for categorization
        """
        item = {
            'timestamp': datetime.now().isoformat(),
            'tool_name': tool_name,
            'tool_args': tool_args,
            'tool_result': tool_result,
            'success': success,
            'tags': tags or [],
            'access_count': 0
        }
        
        # Generate hash for deduplication
        item_hash = self._generate_item_hash(item)
        
        # Check for duplicates if enabled
        if self.deduplication and self._is_duplicate(item_hash):
            self.stats['duplicates_skipped'] += 1
            # Update access count for existing item
            self.items[item_hash]['access_count'] += 1
            self.items.move_to_end(item_hash)  # Move to end (most recent)
            return
        
        # Add new item
        self.items[item_hash] = item
        self.stats['total_added'] += 1
        
        # LRU eviction if over limit
        if len(self.items) > self.max_items:
            # Remove oldest item
            oldest_hash = next(iter(self.items))
            evicted = self.items.pop(oldest_hash)
            self.stats['items_evicted'] += 1
            
            # Optionally add to compressed storage
            if self.compression_enabled:
                self.compressed_items.append(evicted)
        
        # Trigger compression if threshold reached
        if self.compression_enabled and len(self.items) > self.compression_threshold:
            self._compress_old_items()
        
        self.save()
    
    def _compress_old_items(self, keep_recent: int = 20):
        """
        Compress old items by summarizing them
        
        Args:
            keep_recent: Number of recent items to keep uncompressed
        """
        if len(self.items) <= keep_recent:
            return
        
        # Get items to compress (oldest ones)
        items_list = list(self.items.items())
        to_compress = items_list[:-keep_recent]
        to_keep = items_list[-keep_recent:]
        
        # Create summary of compressed items
        summary = {
            'timestamp': datetime.now().isoformat(),
            'compressed_count': len(to_compress),
            'tool_summary': self._summarize_tools([item[1] for item in to_compress]),
            'items': [item[1] for item in to_compress]
        }
        
        self.compressed_items.append(summary)
        self.stats['items_compressed'] += len(to_compress)
        
        # Keep only recent items
        self.items = OrderedDict(to_keep)
        
        # Save compressed items
        self.save_compressed()
    
    def _summarize_tools(self, items: List[Dict[str, Any]]) -> Dict[str, int]:
        """Create summary of tool usage"""
        tool_counts = {}
        for item in items:
            tool_name = item.get('tool_name', 'unknown')
            tool_counts[tool_name] = tool_counts.get(tool_name, 0) + 1
        return tool_counts
    
    def get_session_items(self) -> List[Dict[str, Any]]:
        """Get all active memory items (not compressed)"""
        return list(self.items.values())
    
    def get_recent_items(self, count: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Get recent items from context window
        
        Args:
            count: Number of items to return (default: context_window)
            
        Returns:
            List of recent items
        """
        if count is None:
            count = self.context_window
        
        items_list = list(self.items.values())
        return items_list[-count:] if len(items_list) > count else items_list
    
    def get_relevant_items(
        self,
        query: str,
        max_items: int = 10,
        include_compressed: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Get contextually relevant items based on query
        
        Args:
            query: Query to match against
            max_items: Maximum items to return
            include_compressed: Include compressed items in search
            
        Returns:
            List of relevant items
        """
        query_lower = query.lower()
        relevant = []
        
        # Search active items
        for item in self.items.values():
            # Simple keyword matching (can be enhanced with embeddings)
            tool_name = item.get('tool_name', '').lower()
            tool_result = str(item.get('tool_result', '')).lower()
            
            if query_lower in tool_name or query_lower in tool_result:
                relevant.append(item)
        
        # Optionally search compressed items
        if include_compressed:
            for compressed in self.compressed_items:
                for item in compressed.get('items', []):
                    tool_name = item.get('tool_name', '').lower()
                    tool_result = str(item.get('tool_result', '')).lower()
                    
                    if query_lower in tool_name or query_lower in tool_result:
                        relevant.append(item)
        
        # Sort by timestamp (most recent first) and limit
        relevant.sort(key=lambda x: x.get('timestamp', ''), reverse=True)
        return relevant[:max_items]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics"""
        return {
            **self.stats,
            'active_items': len(self.items),
            'compressed_batches': len(self.compressed_items),
            'max_items': self.max_items,
            'context_window': self.context_window
        }
    
    def clear(self):
        """Clear all memory (active and compressed)"""
        self.items.clear()
        self.compressed_items.clear()
        self.stats = {
            'total_added': 0,
            'duplicates_skipped': 0,
            'items_compressed': 0,
            'items_evicted': 0
        }
        self.save()
        self.save_compressed()
    
    def save(self):
        """Save active memory to JSON file"""
        try:
            data = {
                'items': list(self.items.values()),
                'stats': self.stats
            }
            with open(self.session_file, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Warning: Failed to save memory: {e}")
    
    def load(self):
        """Load memory from JSON file"""
        try:
            with open(self.session_file, 'r') as f:
                data = json.load(f)
            
            # Restore items
            items_list = data.get('items', [])
            self.items = OrderedDict()
            for item in items_list:
                item_hash = self._generate_item_hash(item)
                self.items[item_hash] = item
            
            # Restore stats
            self.stats = data.get('stats', self.stats)
            
        except Exception as e:
            print(f"Warning: Failed to load memory: {e}")
            self.items = OrderedDict()
    
    def save_compressed(self):
        """Save compressed memory to JSON file"""
        try:
            with open(self.compressed_file, 'w') as f:
                json.dump(self.compressed_items, f, indent=2)
        except Exception as e:
            print(f"Warning: Failed to save compressed memory: {e}")
    
    def load_compressed(self):
        """Load compressed memory from JSON file"""
        try:
            with open(self.compressed_file, 'r') as f:
                self.compressed_items = json.load(f)
        except Exception as e:
            print(f"Warning: Failed to load compressed memory: {e}")
            self.compressed_items = []
