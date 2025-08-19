"""
Caching utilities with support for Redis and in-memory caching.

This module provides a unified caching interface with multiple backend implementations,
including Redis and in-memory caching. It supports key-value storage with TTL and
various utility functions for common caching patterns.
"""

import functools
import hashlib
import json
import logging
import threading
import time
from datetime import timedelta
from typing import (
    Any, Callable, Dict, Generic, List, Optional, Type, TypeVar, Union, cast, overload
)

import redis
from pydantic import BaseModel

# Type variable for generic function wrapping
F = TypeVar('F', bound=Callable[..., Any])
T = TypeVar('T')

class CacheConfig(BaseModel):
    """Configuration for caching.
    
    Attributes:
        enabled: Whether caching is enabled (default: True)
        ttl: Default time-to-live in seconds (default: 3600)
        prefix: Prefix for all cache keys (default: "sentiment:")
        max_size: Maximum number of items to store in memory (default: 10000)
    """
    enabled: bool = True
    ttl: int = 3600
    prefix: str = "sentiment:"
    max_size: int = 10000

class BaseCache(Generic[T]):
    """Base cache interface with generic type support.
    
    This class defines the standard interface that all cache implementations
    must follow. It provides basic CRUD operations with optional TTL.
    """
    
    def get(self, key: str, default: Any = None) -> Optional[T]:
        """Get a value from the cache.
        
        Args:
            key: The key to retrieve
            default: Default value if key doesn't exist
            
        Returns:
            The cached value or default if not found
        """
        raise NotImplementedError
    
    def set(self, key: str, value: T, ttl: Optional[int] = None) -> bool:
        """Set a value in the cache.
        
        Args:
            key: The key to set
            value: The value to cache
            ttl: Optional time-to-live in seconds
            
        Returns:
            True if successful, False otherwise
        """
        raise NotImplementedError
    
    def delete(self, key: str) -> bool:
        """Delete a key from the cache.
        
        Args:
            key: The key to delete
            
        Returns:
            True if the key was deleted, False if it didn't exist
        """
        raise NotImplementedError
    
    def exists(self, key: str) -> bool:
        """Check if a key exists in the cache.
        
        Args:
            key: The key to check
            
        Returns:
            True if the key exists, False otherwise
        """
        raise NotImplementedError
    
    def clear(self) -> bool:
        """Clear the entire cache.
        
        Returns:
            True if the cache was cleared successfully
        """
        raise NotImplementedError
    
    def get_or_set(self, key: str, default: T, ttl: Optional[int] = None) -> T:
        """Get a value from the cache, setting it if it doesn't exist.
        
        Args:
            key: The key to get/set
            default: Default value to set if key doesn't exist
            ttl: Optional time-to-live in seconds
            
        Returns:
            The cached or newly set value
        """
        value = self.get(key)
        if value is None:
            self.set(key, default, ttl=ttl)
            return default
        return value

class InMemoryCache(BaseCache[T]):
    """Thread-safe in-memory cache implementation using dictionary.
    
    This implementation uses a combination of a dictionary for O(1) lookups
    and a doubly-linked list for efficient LRU eviction.
    """
    
    class _CacheNode:
        __slots__ = ('key', 'value', 'expires_at', 'created_at', 'prev', 'next')
        
        def __init__(self, key: str, value: Any, expires_at: float):
            self.key = key
            self.value = value
            self.expires_at = expires_at
            self.created_at = time.time()
            self.prev = None
            self.next = None
    
    def __init__(self, config: CacheConfig):
        """Initialize the in-memory cache.
        
        Args:
            config: Cache configuration
        """
        self.config = config
        self._cache: Dict[str, InMemoryCache._CacheNode] = {}
        self._lock = threading.RLock()
        self._head: Optional[InMemoryCache._CacheNode] = None
        self._tail: Optional[InMemoryCache._CacheNode] = None
    
    def _add_to_head(self, node: '_CacheNode') -> None:
        """Add a node to the head of the linked list."""
        node.next = self._head
        node.prev = None
        
        if self._head is not None:
            self._head.prev = node
        
        self._head = node
        
        if self._tail is None:
            self._tail = node
    
    def _remove_node(self, node: '_CacheNode') -> None:
        """Remove a node from the linked list."""
        if node.prev:
            node.prev.next = node.next
        else:
            self._head = node.next
            
        if node.next:
            node.next.prev = node.prev
        else:
            self._tail = node.prev
    
    def _move_to_head(self, node: '_CacheNode') -> None:
        """Move a node to the head of the linked list."""
        if node is self._head:
            return
            
        self._remove_node(node)
        self._add_to_head(node)
    
    def _evict_oldest(self) -> None:
        """Evict the least recently used item."""
        if self._tail is None:
            return
            
        oldest_key = self._tail.key
        del self._cache[oldest_key]
        self._remove_node(self._tail)
    
    def get(self, key: str, default: Any = None) -> Optional[T]:
        """Get a value from the in-memory cache.
        
        Args:
            key: The key to retrieve
            default: Default value if key doesn't exist
            
        Returns:
            The cached value or default if not found/expired
        """
        with self._lock:
            node = self._cache.get(key)
            
            # Key not found
            if node is None:
                return default
                
            # Check if expired
            current_time = time.time()
            if node.expires_at < current_time:
                self._remove_node(node)
                del self._cache[key]
                return default
                
            # Move to head (most recently used)
            self._move_to_head(node)
            return node.value
    
    def set(self, key: str, value: T, ttl: Optional[int] = None) -> bool:
        """Set a value in the in-memory cache.
        
        Args:
            key: The key to set
            value: The value to cache
            ttl: Optional time-to-live in seconds
            
        Returns:
            True if successful, False otherwise
        """
        with self._lock:
            ttl = ttl or self.config.ttl
            expires_at = time.time() + ttl
            
            # Update existing node
            if key in self._cache:
                node = self._cache[key]
                node.value = value
                node.expires_at = expires_at
                self._move_to_head(node)
                return True
                
            # Evict if needed
            if len(self._cache) >= self.config.max_size:
                self._evict_oldest()
            
            # Create new node
            node = InMemoryCache._CacheNode(key, value, expires_at)
            self._cache[key] = node
            self._add_to_head(node)
            return True
    
    def delete(self, key: str) -> bool:
        """Delete a key from the in-memory cache.
        
        Args:
            key: The key to delete
            
        Returns:
            True if the key was deleted, False if it didn't exist
        """
        with self._lock:
            if key not in self._cache:
                return False
                
            node = self._cache[key]
            self._remove_node(node)
            del self._cache[key]
            return True
    
    def exists(self, key: str) -> bool:
        """Check if a key exists in the in-memory cache.
        
        Args:
            key: The key to check
            
        Returns:
            True if the key exists and is not expired, False otherwise
        """
        with self._lock:
            if key not in self._cache:
                return False
                
            node = self._cache[key]
            if node.expires_at < time.time():
                self._remove_node(node)
                del self._cache[key]
                return False
                
            self._move_to_head(node)
            return True
    
    def clear(self) -> bool:
        """Clear the entire in-memory cache.
        
        Returns:
            True if the cache was cleared successfully
        """
        with self._lock:
            self._cache.clear()
            self._head = None
            self._tail = None
            return True

class RedisCache(BaseCache[T]):
    """Redis-based cache implementation with connection pooling and error handling.
    
    This implementation provides a high-performance, distributed cache using Redis.
    It includes automatic reconnection handling and supports various data types.
    """
    
    def __init__(self, config: CacheConfig, **redis_kwargs):
        """Initialize the Redis cache.
        
        Args:
            config: Cache configuration
            **redis_kwargs: Additional Redis connection parameters
        """
        self.config = config
        self.prefix = config.prefix
        self._redis_kwargs = redis_kwargs
        self._redis: Optional[redis.Redis] = None
        self._connect()
    
    def _connect(self) -> None:
        """Establish a connection to Redis."""
        try:
            self._redis = redis.Redis(
                decode_responses=True,
                socket_timeout=5.0,
                socket_connect_timeout=5.0,
                retry_on_timeout=True,
                **self._redis_kwargs
            )
            # Test the connection
            self._redis.ping()
        except redis.RedisError as e:
            self._redis = None
            raise RuntimeError(f"Failed to connect to Redis: {e}") from e
    
    @property
    def redis(self) -> redis.Redis:
        """Get the Redis client with reconnection handling."""
        if self._redis is None:
            self._connect()
        try:
            # Test the connection
            self._redis.ping()  # type: ignore
            return self._redis  # type: ignore
        except (redis.ConnectionError, redis.TimeoutError):
            # Reconnect if connection is lost
            self._connect()
            return self._redis  # type: ignore
    
    def _prefixed(self, key: str) -> str:
        """Add prefix to the key.
        
        Args:
            key: The original key
            
        Returns:
            The prefixed key
        """
        return f"{self.prefix}{key}"
    
    def get(self, key: str, default: Any = None) -> Optional[T]:
        """Get a value from Redis cache.
        
        Args:
            key: The key to retrieve
            default: Default value if key doesn't exist
            
        Returns:
            The cached value or default if not found
        """
        try:
            prefixed_key = self._prefixed(key)
            value = self.redis.get(prefixed_key)
            
            if value is None:
                return default
                
            try:
                return json.loads(value)
            except (json.JSONDecodeError, TypeError):
                return value
                
        except redis.RedisError as e:
            logging.error(f"Error getting cache key {key}: {e}")
            return default
    
    def set(self, key: str, value: T, ttl: Optional[int] = None) -> bool:
        """Set a value in Redis cache.
        
        Args:
            key: The key to set
            value: The value to cache
            ttl: Optional time-to-live in seconds
            
        Returns:
            True if successful, False otherwise
        """
        try:
            prefixed_key = self._prefixed(key)
            ttl = ttl or self.config.ttl
            
            if isinstance(value, (dict, list, tuple, set)):
                value_str = json.dumps(value)
            else:
                value_str = str(value)
                
            return bool(self.redis.set(prefixed_key, value_str, ex=ttl))
            
        except (TypeError, redis.RedisError) as e:
            logging.error(f"Error setting cache key {key}: {e}", exc_info=True)
            return False
    
    def delete(self, key: str) -> bool:
        """Delete a key from Redis cache.
        
        Args:
            key: The key to delete
            
        Returns:
            True if the key was deleted, False otherwise
        """
        try:
            prefixed_key = self._prefixed(key)
            return bool(self.redis.delete(prefixed_key))
        except redis.RedisError as e:
            logging.error(f"Error deleting cache key {key}: {e}")
            return False
    
    def exists(self, key: str) -> bool:
        """Check if a key exists in Redis cache.
        
        Args:
            key: The key to check
            
        Returns:
            True if the key exists, False otherwise
        """
        try:
            prefixed_key = self._prefixed(key)
            return bool(self.redis.exists(prefixed_key))
        except redis.RedisError as e:
            logging.error(f"Error checking if cache key {key} exists: {e}")
            return False
    
    def clear(self) -> bool:
        """Clear all keys with the configured prefix.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            pattern = f"{self.prefix}*"
            keys = self.redis.keys(pattern)
            if keys:
                return bool(self.redis.delete(*keys)) > 0
            return True
        except redis.RedisError as e:
            logging.error(f"Error clearing cache: {e}")
            return False

def get_cache(config: Optional[CacheConfig] = None, **kwargs) -> BaseCache:
    """
    Get a cache instance based on configuration.
    
    Args:
        config: Cache configuration
        **kwargs: Additional arguments for Redis connection
        
    Returns:
        Cache instance (RedisCache if Redis is available, otherwise InMemoryCache)
    """
    config = config or CacheConfig()
    
    # Try to use Redis if available
    try:
        return RedisCache(config, **kwargs)
    except Exception as e:
        logging.warning(f"Redis not available, falling back to in-memory cache: {e}")
        return InMemoryCache(config)

def cache_key_generator(
    func: Callable[..., Any], 
    args: tuple, 
    kwargs: Dict[str, Any], 
    prefix: str = "",
    exclude_args: Optional[List[str]] = None
) -> str:
    """
    Generate a cache key from function arguments.
    
    Args:
        func: The function being cached
        args: Positional arguments
        kwargs: Keyword arguments
        prefix: Optional prefix for the key
        exclude_args: Argument names to exclude from the key
        
    Returns:
        A string key
    """
    exclude_args = exclude_args or []
    
    # Get function name
    key_parts = [prefix, func.__module__, func.__name__]
    
    # Add positional arguments
    for i, arg in enumerate(args):
        if f"arg{i}" not in exclude_args:
            key_parts.append(str(arg))
    
    # Add keyword arguments
    for k, v in sorted(kwargs.items()):
        if k not in exclude_args:
            key_parts.append(f"{k}={v}")
    
    # Create a hash of the key parts
    key_str = ":".join(map(str, key_parts))
    return hashlib.md5(key_str.encode('utf-8')).hexdigest()

def cached(
    ttl: Union[int, timedelta] = 3600,
    key_func: Optional[Callable[..., str]] = None,
    cache: Optional[BaseCache] = None,
    **cache_kwargs
) -> Callable[[F], F]:
    """
    Decorator to cache function results.
    
    Args:
        ttl: Time to live in seconds or as timedelta
        key_func: Function to generate cache key
        cache: Cache instance to use
        **cache_kwargs: Additional cache configuration
        
    Returns:
        Decorated function with caching
    """
    if isinstance(ttl, timedelta):
        ttl = int(ttl.total_seconds())
    
    cache = cache or get_cache(CacheConfig(ttl=ttl, **cache_kwargs))
    
    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Generate cache key
            key = key_func(*args, **kwargs) if key_func else cache_key_generator(func, args, kwargs)
            
            # Try to get from cache
            if cache is not None:
                try:
                    cached_result = cache.get(key)
                    if cached_result is not None:
                        return cached_result
                except Exception as e:
                    logging.warning(f"Cache get failed: {e}")
            
            # Call the function
            result = func(*args, **kwargs)
            
            # Store in cache
            if cache is not None:
                try:
                    cache.set(key, result, ttl=ttl)
                except Exception as e:
                    logging.warning(f"Cache set failed: {e}")
            
            return result
        
        # Clear cache for this function
        def clear_cache() -> None:
            if cache is not None:
                cache.clear()
        
        wrapper.clear_cache = clear_cache  # type: ignore
        return cast(F, wrapper)
    
    return decorator

# Default cache instance
default_cache = get_cache()
