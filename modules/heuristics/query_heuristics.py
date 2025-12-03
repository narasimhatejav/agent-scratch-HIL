"""
Query Heuristics - Applied to user queries before processing

Includes:
1. QueryLengthFilter - Prevents overly long/complex queries
2. PIIRedaction - Redacts personally identifiable information
3. QueryDeduplication - Detects duplicate queries
4. AmbiguityDetection - Flags vague queries
5. QueryIntentClassification - Classifies query type
"""

import re
import hashlib
from typing import Any, Dict, List, Optional, Set
from collections import OrderedDict
from modules.heuristics.base import BaseHeuristic, HeuristicResult, HeuristicStatus


class QueryLengthFilter(BaseHeuristic):
    """Prevents extremely long or overly complex queries"""
    
    def __init__(self, enabled: bool = True, config: Optional[Dict[str, Any]] = None):
        super().__init__(enabled, config)
        self.max_words = self.config.get('max_words', 500)
        self.max_chars = self.config.get('max_chars', 5000)
        self.max_sentence_length = self.config.get('max_sentence_length', 100)
        self.auto_truncate = self.config.get('auto_truncate', False)
    
    async def check(self, data: Any, context: Optional[Dict[str, Any]] = None) -> HeuristicResult:
        query = str(data)
        
        word_count = len(query.split())
        char_count = len(query)
        
        # Check limits
        if word_count > self.max_words or char_count > self.max_chars:
            if self.auto_truncate:
                # Truncate to limits
                words = query.split()[:self.max_words]
                truncated = ' '.join(words)[:self.max_chars]
                return HeuristicResult(
                    status=HeuristicStatus.MODIFIED,
                    modified_input=truncated,
                    metadata={'original_length': word_count, 'truncated_length': len(truncated.split())},
                    message=f"Query truncated from {word_count} to {len(truncated.split())} words"
                )
            else:
                return HeuristicResult(
                    status=HeuristicStatus.FAILED,
                    metadata={'word_count': word_count, 'char_count': char_count},
                    message=f"Query exceeds limits (words: {word_count}/{self.max_words}, chars: {char_count}/{self.max_chars})"
                )
        
        # Check sentence complexity
        sentences = re.split(r'[.!?]+', query)
        long_sentences = [s for s in sentences if len(s.split()) > self.max_sentence_length]
        
        if long_sentences:
            return HeuristicResult(
                status=HeuristicStatus.WARNING,
                modified_input=query,
                metadata={'long_sentence_count': len(long_sentences)},
                message=f"Query contains {len(long_sentences)} overly complex sentence(s)"
            )
        
        return HeuristicResult(
            status=HeuristicStatus.PASSED,
            modified_input=query,
            message="Query length and complexity acceptable"
        )


class PIIRedaction(BaseHeuristic):
    """Automatically detects and masks sensitive personal information"""
    
    # Regex patterns for PII detection
    SSN_PATTERN = r'\b\d{3}-\d{2}-\d{4}\b'
    CREDIT_CARD_PATTERN = r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b'
    EMAIL_PATTERN = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    PHONE_PATTERN = r'\b(\+\d{1,2}\s?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b'
    
    def __init__(self, enabled: bool = True, config: Optional[Dict[str, Any]] = None):
        super().__init__(enabled, config)
        self.redact_ssn = self.config.get('redact_ssn', True)
        self.redact_credit_card = self.config.get('redact_credit_card', True)
        self.redact_email = self.config.get('redact_email', True)
        self.redact_phone = self.config.get('redact_phone', True)
        self.replacement = self.config.get('replacement', '***REDACTED***')
    
    async def check(self, data: Any, context: Optional[Dict[str, Any]] = None) -> HeuristicResult:
        query = str(data)
        original_query = query
        redacted_items = []
        
        # Redact SSN
        if self.redact_ssn:
            matches = re.findall(self.SSN_PATTERN, query)
            if matches:
                query = re.sub(self.SSN_PATTERN, self.replacement, query)
                redacted_items.extend([('SSN', m) for m in matches])
        
        # Redact credit cards
        if self.redact_credit_card:
            matches = re.findall(self.CREDIT_CARD_PATTERN, query)
            if matches:
                query = re.sub(self.CREDIT_CARD_PATTERN, self.replacement, query)
                redacted_items.extend([('Credit Card', m) for m in matches])
        
        # Redact emails
        if self.redact_email:
            matches = re.findall(self.EMAIL_PATTERN, query)
            if matches:
                query = re.sub(self.EMAIL_PATTERN, self.replacement, query)
                redacted_items.extend([('Email', m) for m in matches])
        
        # Redact phone numbers
        if self.redact_phone:
            matches = re.findall(self.PHONE_PATTERN, query)
            if matches:
                query = re.sub(self.PHONE_PATTERN, self.replacement, query)
                redacted_items.extend([('Phone', m) for m in matches])
        
        if redacted_items:
            return HeuristicResult(
                status=HeuristicStatus.MODIFIED,
                modified_input=query,
                metadata={'redacted_items': redacted_items, 'count': len(redacted_items)},
                message=f"Redacted {len(redacted_items)} PII item(s): {', '.join([t for t, _ in redacted_items])}"
            )
        
        return HeuristicResult(
            status=HeuristicStatus.PASSED,
            modified_input=query,
            message="No PII detected"
        )


class QueryDeduplication(BaseHeuristic):
    """Caches and identifies duplicate or similar queries"""
    
    def __init__(self, enabled: bool = True, config: Optional[Dict[str, Any]] = None):
        super().__init__(enabled, config)
        self.cache_size = self.config.get('cache_size', 100)
        self.similarity_threshold = self.config.get('similarity_threshold', 0.9)
        self.use_exact_match = self.config.get('use_exact_match', True)
        
        # LRU cache for queries
        self.query_cache: OrderedDict[str, str] = OrderedDict()
    
    def _get_query_hash(self, query: str) -> str:
        """Generate MD5 hash for query"""
        return hashlib.md5(query.lower().strip().encode()).hexdigest()
    
    def _calculate_similarity(self, query1: str, query2: str) -> float:
        """Calculate word overlap similarity"""
        words1 = set(query1.lower().split())
        words2 = set(query2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union) if union else 0.0
    
    async def check(self, data: Any, context: Optional[Dict[str, Any]] = None) -> HeuristicResult:
        query = str(data)
        query_hash = self._get_query_hash(query)
        
        # Check for exact match
        if self.use_exact_match and query_hash in self.query_cache:
            return HeuristicResult(
                status=HeuristicStatus.WARNING,
                modified_input=query,
                metadata={'match_type': 'exact', 'cached_query': self.query_cache[query_hash]},
                message="Exact duplicate query detected"
            )
        
        # Check for similar queries
        for cached_hash, cached_query in self.query_cache.items():
            similarity = self._calculate_similarity(query, cached_query)
            if similarity >= self.similarity_threshold:
                return HeuristicResult(
                    status=HeuristicStatus.WARNING,
                    modified_input=query,
                    metadata={'match_type': 'similar', 'similarity': similarity, 'cached_query': cached_query},
                    message=f"Similar query detected (similarity: {similarity:.2f})"
                )
        
        # Add to cache
        self.query_cache[query_hash] = query
        
        # LRU eviction
        if len(self.query_cache) > self.cache_size:
            self.query_cache.popitem(last=False)
        
        return HeuristicResult(
            status=HeuristicStatus.PASSED,
            modified_input=query,
            message="New unique query"
        )


class AmbiguityDetection(BaseHeuristic):
    """Flags vague or ambiguous queries that may need clarification"""
    
    VAGUE_WORDS = {
        'this', 'that', 'it', 'something', 'anything', 'someone', 'anyone',
        'somewhere', 'anywhere', 'thing', 'stuff', 'things', 'some', 'any'
    }
    
    QUESTION_WORDS = {
        'what', 'when', 'where', 'who', 'why', 'how', 'which', 'whose'
    }
    
    def __init__(self, enabled: bool = True, config: Optional[Dict[str, Any]] = None):
        super().__init__(enabled, config)
        self.min_query_length = self.config.get('min_query_length', 3)
        self.vague_words = set(self.config.get('vague_words', self.VAGUE_WORDS))
        self.pronoun_threshold = self.config.get('pronoun_threshold', 0.3)
    
    async def check(self, data: Any, context: Optional[Dict[str, Any]] = None) -> HeuristicResult:
        query = str(data)
        words = query.lower().split()
        
        # Check minimum length
        if len(words) < self.min_query_length:
            return HeuristicResult(
                status=HeuristicStatus.WARNING,
                modified_input=query,
                metadata={'word_count': len(words), 'min_required': self.min_query_length},
                message=f"Query too short ({len(words)} words, minimum {self.min_query_length})"
            )
        
        # Count vague words
        vague_count = sum(1 for word in words if word in self.vague_words)
        vague_ratio = vague_count / len(words) if words else 0
        
        # Check for question words (positive indicator)
        has_question_word = any(word in self.QUESTION_WORDS for word in words)
        
        # Calculate clarity score
        clarity_score = 1.0 - vague_ratio
        if has_question_word:
            clarity_score += 0.2  # Bonus for question words
        
        if vague_ratio > self.pronoun_threshold:
            return HeuristicResult(
                status=HeuristicStatus.WARNING,
                modified_input=query,
                metadata={
                    'vague_count': vague_count,
                    'vague_ratio': vague_ratio,
                    'clarity_score': clarity_score
                },
                message=f"Query contains too many vague words ({vague_count}/{len(words)}, {vague_ratio:.1%})"
            )
        
        return HeuristicResult(
            status=HeuristicStatus.PASSED,
            modified_input=query,
            metadata={'clarity_score': clarity_score},
            message=f"Query is clear and specific (clarity: {clarity_score:.2f})"
        )


class QueryIntentClassification(BaseHeuristic):
    """Classifies query type to enable routing to specialized pipelines"""
    
    DEFAULT_INTENTS = {
        'search': ['search', 'find', 'look up', 'lookup', 'information about', 'tell me about', 'what is', 'who is'],
        'calculation': ['calculate', 'compute', 'solve', 'math', 'equation', 'formula', 'sum', 'average', 'multiply', 'divide'],
        'summarization': ['summarize', 'summary', 'explain', 'describe', 'overview', 'brief'],
        'comparison': ['compare', 'difference', 'versus', 'vs', 'better', 'worse', 'contrast'],
        'question': ['how', 'why', 'when', 'where', 'what', 'who', 'which']
    }
    
    def __init__(self, enabled: bool = True, config: Optional[Dict[str, Any]] = None):
        super().__init__(enabled, config)
        self.intents = self.config.get('intents', self.DEFAULT_INTENTS)
    
    async def check(self, data: Any, context: Optional[Dict[str, Any]] = None) -> HeuristicResult:
        query = str(data).lower()
        
        detected_intents = []
        
        for intent, keywords in self.intents.items():
            for keyword in keywords:
                if keyword in query:
                    detected_intents.append(intent)
                    break
        
        # Remove duplicates while preserving order
        detected_intents = list(dict.fromkeys(detected_intents))
        
        primary_intent = detected_intents[0] if detected_intents else 'general'
        
        return HeuristicResult(
            status=HeuristicStatus.PASSED,
            modified_input=data,
            metadata={
                'primary_intent': primary_intent,
                'all_intents': detected_intents,
                'intent_count': len(detected_intents)
            },
            message=f"Classified as '{primary_intent}' intent"
        )
