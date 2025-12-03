"""
Cache Module - Multi-Level Caching System

Provides:
- Tool result caching with TTL
- LLM response caching
- Embedding caching
- LRU eviction policy
- Persistent cache to disk
- Cache statistics and monitoring
"""

import json
import hashlib
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from collections import OrderedDict
from datetime import datetime


class CacheEntry:
    """Single cache entry with TTL and metadata"""
    
    def __init__(self, key: str, value: Any, ttl: int):
        """
        Initialize cache entry
        
        Args:
            key: Cache key
            value: Cached value
            ttl: Time-to-live in seconds
        """
        self.key = key
        self.value = value
        self.ttl = ttl
        self.created_at = time.time()
        self.last_accessed = time.time()
        self.access_count = 0
    
    def is_expired(self) -> bool:
        """Check if entry has expired"""
        if self.ttl <= 0:  # No expiration
            return False
        return (time.time() - self.created_at) > self.ttl
    
    def access(self) -> Any:
        """Access the cached value and update metadata"""
        self.last_accessed = time.time()
        self.access_count += 1
        return self.value
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize entry to dictionary"""
        return {
            'key': self.key,
            'value': self.value,
            'ttl': self.ttl,
            'created_at': self.created_at,
            'last_accessed': self.last_accessed,
            'access_count': self.access_count
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CacheEntry':
        """Deserialize entry from dictionary"""
        entry = cls(data['key'], data['value'], data['ttl'])
        entry.created_at = data['created_at']
        entry.last_accessed = data['last_accessed']
        entry.access_count = data['access_count']
        return entry


class LRUCache:
    """Generic LRU cache with TTL support"""
    
    def __init__(self, max_size: int = 1000, default_ttl: int = 3600):
        """
        Initialize LRU cache
        
        Args:
            max_size: Maximum number of entries
            default_ttl: Default time-to-live in seconds (0 = no expiration)
        """
        self.max_size = max_size
        self.default_ttl = default_ttl
        self.cache: OrderedDict[str, CacheEntry] = OrderedDict()
        
        # Statistics
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.expirations = 0
    
    def _make_key(self, *args, **kwargs) -> str:
        """Generate cache key from arguments"""
        key_data = {
            'args': args,
            'kwargs': kwargs
        }
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.sha256(key_str.encode()).hexdigest()
    
    def get(self, key: str) -> Optional[Any]:
        """
        Get value from cache
        
        Args:
            key: Cache key
            
        Returns:
            Cached value or None if not found/expired
        """
        if key not in self.cache:
            self.misses += 1
            return None
        
        entry = self.cache[key]
        
        # Check expiration
        if entry.is_expired():
            self.expirations += 1
            self.misses += 1
            del self.cache[key]
            return None
        
        # Move to end (most recently used)
        self.cache.move_to_end(key)
        self.hits += 1
        
        return entry.access()
    
    def put(self, key: str, value: Any, ttl: Optional[int] = None):
        """
        Put value in cache
        
        Args:
            key: Cache key
            value: Value to cache
            ttl: Optional TTL override
        """
        # Use default TTL if not specified
        if ttl is None:
            ttl = self.default_ttl
        
        # Remove existing entry if present
        if key in self.cache:
            del self.cache[key]
        
        # Create new entry
        entry = CacheEntry(key, value, ttl)
        self.cache[key] = entry
        
        # Evict oldest if over capacity
        if len(self.cache) > self.max_size:
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
            self.evictions += 1
    
    def clear(self):
        """Clear all cache entries"""
        self.cache.clear()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.expirations = 0
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        total_requests = self.hits + self.misses
        hit_rate = (self.hits / total_requests * 100) if total_requests > 0 else 0
        
        return {
            'size': len(self.cache),
            'max_size': self.max_size,
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': f"{hit_rate:.2f}%",
            'evictions': self.evictions,
            'expirations': self.expirations
        }
    
    def save_to_disk(self, filepath: Path):
        """Save cache to disk"""
        try:
            data = {
                'entries': [entry.to_dict() for entry in self.cache.values()],
                'stats': {
                    'hits': self.hits,
                    'misses': self.misses,
                    'evictions': self.evictions,
                    'expirations': self.expirations
                }
            }
            
            filepath.parent.mkdir(parents=True, exist_ok=True)
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Warning: Failed to save cache to disk: {e}")
    
    def load_from_disk(self, filepath: Path):
        """Load cache from disk"""
        try:
            if not filepath.exists():
                return
            
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            # Restore entries (skip expired ones)
            for entry_data in data.get('entries', []):
                entry = CacheEntry.from_dict(entry_data)
                if not entry.is_expired():
                    self.cache[entry.key] = entry
            
            # Restore stats
            stats = data.get('stats', {})
            self.hits = stats.get('hits', 0)
            self.misses = stats.get('misses', 0)
            self.evictions = stats.get('evictions', 0)
            self.expirations = stats.get('expirations', 0)
            
        except Exception as e:
            print(f"Warning: Failed to load cache from disk: {e}")


class ToolCache(LRUCache):
    """Specialized cache for tool results"""
    
    def make_key(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Generate cache key for tool call"""
        return self._make_key(tool_name, **arguments)
    
    def get_tool_result(self, tool_name: str, arguments: Dict[str, Any]) -> Optional[Any]:
        """Get cached tool result"""
        key = self.make_key(tool_name, arguments)
        return self.get(key)
    
    def cache_tool_result(self, tool_name: str, arguments: Dict[str, Any], result: Any, ttl: Optional[int] = None):
        """Cache tool result"""
        key = self.make_key(tool_name, arguments)
        self.put(key, result, ttl)


class LLMCache(LRUCache):
    """Specialized cache for LLM responses"""
    
    def make_key(self, prompt: str, temperature: float, model: str = "") -> str:
        """Generate cache key for LLM call"""
        return self._make_key(prompt, temperature, model)
    
    def get_response(self, prompt: str, temperature: float, model: str = "") -> Optional[str]:
        """Get cached LLM response"""
        key = self.make_key(prompt, temperature, model)
        return self.get(key)
    
    def cache_response(self, prompt: str, temperature: float, response: str, model: str = "", ttl: Optional[int] = None):
        """Cache LLM response"""
        key = self.make_key(prompt, temperature, model)
        self.put(key, response, ttl)


class EmbeddingCache(LRUCache):
    """Specialized cache for embeddings"""
    
    def make_key(self, text: str, model: str = "") -> str:
        """Generate cache key for embedding"""
        return self._make_key(text, model)
    
    def get_embedding(self, text: str, model: str = "") -> Optional[list]:
        """Get cached embedding"""
        key = self.make_key(text, model)
        return self.get(key)
    
    def cache_embedding(self, text: str, embedding: list, model: str = "", ttl: Optional[int] = None):
        """Cache embedding"""
        key = self.make_key(text, model)
        self.put(key, embedding, ttl)


class CacheManager:
    """Unified cache management for all cache types"""
    
    def __init__(self, config: Dict[str, Any], cache_dir: str = "memory/cache"):
        """
        Initialize cache manager
        
        Args:
            config: Cache configuration from profiles.yaml
            cache_dir: Directory for persistent cache files
        """
        self.config = config
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize caches
        self.tool_cache = None
        self.llm_cache = None
        self.embedding_cache = None
        
        if config.get('enabled', True):
            # Tool cache
            if config.get('tool_cache', {}).get('enabled', True):
                tool_config = config['tool_cache']
                self.tool_cache = ToolCache(
                    max_size=tool_config.get('max_size', 1000),
                    default_ttl=tool_config.get('ttl', 3600)
                )
                
                # Load from disk if persistence enabled
                if tool_config.get('persist', True):
                    self.tool_cache.load_from_disk(self.cache_dir / 'tool_cache.json')
            
            # LLM cache
            if config.get('llm_cache', {}).get('enabled', True):
                llm_config = config['llm_cache']
                self.llm_cache = LLMCache(
                    max_size=llm_config.get('max_size', 500),
                    default_ttl=llm_config.get('ttl', 7200)
                )
                
                # Load from disk if persistence enabled
                if llm_config.get('persist', True):
                    self.llm_cache.load_from_disk(self.cache_dir / 'llm_cache.json')
            
            # Embedding cache
            if config.get('embedding_cache', {}).get('enabled', True):
                emb_config = config['embedding_cache']
                self.embedding_cache = EmbeddingCache(
                    max_size=emb_config.get('max_size', 2000),
                    default_ttl=emb_config.get('ttl', 86400)
                )
                
                # Load from disk if persistence enabled
                if emb_config.get('persist', True):
                    self.embedding_cache.load_from_disk(self.cache_dir / 'embedding_cache.json')
    
    def save_all(self):
        """Save all caches to disk"""
        if self.tool_cache and self.config.get('tool_cache', {}).get('persist', True):
            self.tool_cache.save_to_disk(self.cache_dir / 'tool_cache.json')
        
        if self.llm_cache and self.config.get('llm_cache', {}).get('persist', True):
            self.llm_cache.save_to_disk(self.cache_dir / 'llm_cache.json')
        
        if self.embedding_cache and self.config.get('embedding_cache', {}).get('persist', True):
            self.embedding_cache.save_to_disk(self.cache_dir / 'embedding_cache.json')
    
    def clear_all(self):
        """Clear all caches"""
        if self.tool_cache:
            self.tool_cache.clear()
        if self.llm_cache:
            self.llm_cache.clear()
        if self.embedding_cache:
            self.embedding_cache.clear()
    
    def get_all_stats(self) -> Dict[str, Any]:
        """Get statistics for all caches"""
        stats = {}
        
        if self.tool_cache:
            stats['tool_cache'] = self.tool_cache.get_stats()
        
        if self.llm_cache:
            stats['llm_cache'] = self.llm_cache.get_stats()
        
        if self.embedding_cache:
            stats['embedding_cache'] = self.embedding_cache.get_stats()
        
        return stats
