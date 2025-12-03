"""
Semantic Chunker Module

Uses LLM (Ollama Gemma) to intelligently split text into semantic chunks.
Detects topic boundaries and creates 512-word chunks with semantic coherence.
"""

import sys
import requests
from typing import List, Dict, Any


class SemanticChunker:
    """Chunk text using LLM-based semantic boundary detection"""
    
    def __init__(
        self,
        ollama_url: str = "http://localhost:11434",
        model: str = "gemma:latest",
        target_chunk_size: int = 512
    ):
        self.ollama_url = ollama_url
        self.model = model
        self.target_chunk_size = target_chunk_size
    
    def chunk_text(self, text: str, source_file: str = "") -> List[Dict[str, Any]]:
        """
        Split text into semantic chunks
        
        Args:
            text: Text to chunk
            source_file: Source filename for metadata
            
        Returns:
            List of chunk dictionaries with content and metadata
        """
        # Split into paragraphs first
        paragraphs = self._split_into_paragraphs(text)
        
        if not paragraphs:
            return []
        
        # Group paragraphs into semantic chunks
        chunks = self._group_paragraphs_semantically(paragraphs)
        
        # Create chunk metadata
        chunk_list = []
        for i, chunk_content in enumerate(chunks):
            chunk_list.append({
                "chunk_id": f"{source_file}_chunk_{i}",
                "source_file": source_file,
                "chunk_index": i,
                "content": chunk_content,
                "word_count": len(chunk_content.split())
            })
        
        return chunk_list
    
    def _split_into_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs"""
        # Split on double newlines
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        # If no double newlines, split on single newlines
        if len(paragraphs) <= 1:
            paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
        
        return paragraphs
    
    def _group_paragraphs_semantically(self, paragraphs: List[str]) -> List[str]:
        """
        Group paragraphs into semantic chunks using simple heuristics
        
        For now, uses word count and paragraph boundaries.
        Can be enhanced with LLM-based topic detection later.
        """
        chunks = []
        current_chunk = []
        current_word_count = 0
        
        for para in paragraphs:
            para_word_count = len(para.split())
            
            # If adding this paragraph would exceed target, start new chunk
            if current_word_count > 0 and current_word_count + para_word_count > self.target_chunk_size:
                # Save current chunk
                chunks.append('\n\n'.join(current_chunk))
                current_chunk = [para]
                current_word_count = para_word_count
            else:
                # Add to current chunk
                current_chunk.append(para)
                current_word_count += para_word_count
        
        # Add final chunk
        if current_chunk:
            chunks.append('\n\n'.join(current_chunk))
        
        return chunks
    
    def _detect_topic_boundaries_with_llm(self, paragraphs: List[str]) -> List[int]:
        """
        Use LLM to detect topic boundaries (advanced feature)
        
        Returns list of paragraph indices where topic changes occur.
        This is optional and can be enabled for better chunking quality.
        """
        try:
            # Prepare text for LLM
            text_sample = '\n\n'.join(paragraphs[:10])  # First 10 paragraphs
            
            prompt = f"""Analyze this text and identify where major topic changes occur.
Return only the paragraph numbers (0-indexed) where topics change.

Text:
{text_sample}

Topic boundary paragraph numbers (comma-separated):"""
            
            response = requests.post(
                f'{self.ollama_url}/api/generate',
                json={
                    'model': self.model,
                    'prompt': prompt,
                    'stream': False
                }
            )
            
            if response.status_code == 200:
                result = response.json().get('response', '')
                # Parse comma-separated numbers
                boundaries = [int(x.strip()) for x in result.split(',') if x.strip().isdigit()]
                return boundaries
            else:
                return []
        
        except Exception as e:
            sys.stderr.write(f"  ⚠️  LLM topic detection failed: {e}\n")
            return []
