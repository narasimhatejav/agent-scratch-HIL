"""
Result Heuristics - Applied to results before returning to user

Includes:
1. ConfidenceThreshold - Filters low-confidence results
2. HallucinationDetection - Checks for ungrounded claims
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple
from modules.heuristics.base import BaseHeuristic, HeuristicResult, HeuristicStatus


class ConfidenceThreshold(BaseHeuristic):
    """Only returns results that meet minimum confidence/quality criteria"""
    
    HEDGING_WORDS = {
        'maybe', 'perhaps', 'possibly', 'might', 'could', 'probably', 
        'uncertain', 'unsure', 'unclear', 'not sure', "don't know",
        'it seems', 'appears to', 'likely', 'unlikely'
    }
    
    def __init__(self, enabled: bool = True, config: Optional[Dict[str, Any]] = None):
        super().__init__(enabled, config)
        self.min_confidence = self.config.get('min_confidence', 0.7)
        self.check_hedging_words = self.config.get('check_hedging_words', True)
        self.hedging_words = set(self.config.get('hedging_words', self.HEDGING_WORDS))
        self.hedging_threshold = self.config.get('hedging_threshold', 2)
    
    def _calculate_confidence(self, text: str, external_score: Optional[float] = None) -> float:
        """Calculate confidence score"""
        if external_score is not None:
            return external_score
            
        if not self.check_hedging_words:
            return 1.0
            
        text_lower = text.lower()
        hedging_count = 0
        
        for word in self.hedging_words:
            hedging_count += text_lower.count(word)
            
        # Simple linear penalty
        penalty = min(0.5, hedging_count * 0.1)
        return 1.0 - penalty
    
    async def check(self, data: Any, context: Optional[Dict[str, Any]] = None) -> HeuristicResult:
        """
        Check result confidence
        
        Args:
            data: Result text or object
            context: Optional context with 'confidence_score'
        """
        text = str(data)
        external_score = context.get('confidence_score') if context else None
        
        confidence = self._calculate_confidence(text, external_score)
        
        if confidence < self.min_confidence:
            return HeuristicResult(
                status=HeuristicStatus.FAILED,
                metadata={'confidence': confidence, 'threshold': self.min_confidence},
                message=f"Confidence score {confidence:.2f} below threshold {self.min_confidence}"
            )
        elif confidence < 0.85:
            return HeuristicResult(
                status=HeuristicStatus.WARNING,
                modified_input=data,
                metadata={'confidence': confidence},
                message=f"Moderate confidence score: {confidence:.2f}"
            )
        
        return HeuristicResult(
            status=HeuristicStatus.PASSED,
            modified_input=data,
            metadata={'confidence': confidence},
            message=f"High confidence score: {confidence:.2f}"
        )


class HallucinationDetection(BaseHeuristic):
    """Catches when LLM generates ungrounded or fabricated information"""
    
    SUSPICIOUS_PATTERNS = [
        r"the document (says|states|mentions)",
        r"according to (the|this)",
        r"as stated in",
        r"the data shows",
        r"research indicates"
    ]
    
    def __init__(self, enabled: bool = True, config: Optional[Dict[str, Any]] = None):
        super().__init__(enabled, config)
        self.require_grounding = self.config.get('require_grounding', True)
        self.check_specific_claims = self.config.get('check_specific_claims', True)
        self.suspicious_patterns = [re.compile(p, re.IGNORECASE) for p in 
                                   self.config.get('suspicious_patterns', self.SUSPICIOUS_PATTERNS)]
    
    def _extract_claims(self, text: str) -> List[str]:
        """Extract factual claims from result"""
        # Simplified claim extraction: sentences with numbers or specific entities
        # In a real system, this would use NLP or an LLM
        sentences = re.split(r'[.!?]+', text)
        claims = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
                
            # Check for suspicious patterns indicating citation
            if any(p.search(sentence) for p in self.suspicious_patterns):
                claims.append(sentence)
                continue
                
            # Check for numbers (often factual claims)
            if re.search(r'\d+', sentence):
                claims.append(sentence)
        
        return claims
    
    def _check_grounding(self, claim: str, tool_outputs: List[str]) -> float:
        """
        Verify claim against tool outputs
        Returns grounding score (0.0 to 1.0)
        """
        if not tool_outputs:
            return 0.0
            
        claim_lower = claim.lower()
        claim_words = set(re.findall(r'\w+', claim_lower))
        
        # Remove stop words (simplified)
        stop_words = {'the', 'a', 'an', 'in', 'on', 'at', 'to', 'for', 'of', 'and', 'or', 'is', 'are', 'was', 'were'}
        claim_words = {w for w in claim_words if w not in stop_words}
        
        if not claim_words:
            return 1.0
            
        max_overlap = 0.0
        
        for output in tool_outputs:
            output_lower = str(output).lower()
            output_words = set(re.findall(r'\w+', output_lower))
            
            intersection = claim_words.intersection(output_words)
            overlap = len(intersection) / len(claim_words)
            max_overlap = max(max_overlap, overlap)
            
        return max_overlap
    
    async def check(self, data: Any, context: Optional[Dict[str, Any]] = None) -> HeuristicResult:
        """
        Check for hallucinations
        
        Args:
            data: Result text
            context: Must contain 'tool_outputs' (list of strings)
        """
        text = str(data)
        tool_outputs = context.get('tool_outputs', []) if context else []
        
        if not self.require_grounding:
            return HeuristicResult(
                status=HeuristicStatus.PASSED,
                modified_input=data,
                message="Grounding check disabled"
            )
            
        claims = self._extract_claims(text)
        
        if not claims:
            return HeuristicResult(
                status=HeuristicStatus.PASSED,
                modified_input=data,
                message="No specific factual claims detected"
            )
            
        if not tool_outputs:
            # If we have claims but no source material, that's suspicious
            return HeuristicResult(
                status=HeuristicStatus.WARNING,
                modified_input=data,
                metadata={'claim_count': len(claims)},
                message=f"Detected {len(claims)} claims but no tool outputs provided for grounding"
            )
            
        # Check grounding for each claim
        ungrounded_claims = []
        partial_claims = []
        
        total_score = 0.0
        
        for claim in claims:
            score = self._check_grounding(claim, tool_outputs)
            total_score += score
            
            if score < 0.3:
                ungrounded_claims.append(claim)
            elif score < 0.7:
                partial_claims.append(claim)
                
        avg_score = total_score / len(claims)
        
        if ungrounded_claims:
            return HeuristicResult(
                status=HeuristicStatus.FAILED,
                metadata={
                    'grounding_score': avg_score,
                    'ungrounded_count': len(ungrounded_claims),
                    'ungrounded_claims': ungrounded_claims[:3]  # Show first 3
                },
                message=f"Detected {len(ungrounded_claims)} ungrounded claims (potential hallucination)"
            )
            
        if partial_claims:
            return HeuristicResult(
                status=HeuristicStatus.WARNING,
                modified_input=data,
                metadata={
                    'grounding_score': avg_score,
                    'partial_count': len(partial_claims)
                },
                message=f"Detected {len(partial_claims)} partially grounded claims"
            )
            
        return HeuristicResult(
            status=HeuristicStatus.PASSED,
            modified_input=data,
            metadata={'grounding_score': avg_score},
            message=f"All {len(claims)} claims appear grounded"
        )
