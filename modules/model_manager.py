"""
Model Manager - LLM Abstraction Layer

Supports multiple LLM providers:
- Gemini (Google Generative AI)
- Ollama (local models)

Handles text generation and embeddings for vector search.
"""

import os
import json
import requests
from typing import Optional, Dict, Any
from pathlib import Path


class ModelManager:
    """
    Abstraction layer for LLM providers
    
    Supports:
    - Text generation (Gemini, Ollama)
    - Embeddings generation (Ollama nomic-embed-text)
    """
    
    def __init__(self, llm_config: Dict[str, Any]):
        """
        Initialize model manager with configuration
        
        Args:
            llm_config: LLM configuration from agent profile
        """
        self.llm_config = llm_config
        self.text_model = llm_config.get('text_generation', 'gemini')
        self.embedding_model = llm_config.get('embedding', 'nomic')
        
        # Load model configurations
        models_path = Path("config/models.json")
        with open(models_path, 'r') as f:
            self.model_configs = json.load(f)
    
    async def generate_text(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> str:
        """
        Generate text using configured LLM provider
        
        Args:
            prompt: Input prompt
            temperature: Optional temperature override
            max_tokens: Optional max tokens override
            
        Returns:
            Generated text
        """
        if temperature is None:
            temperature = self.llm_config.get('temperature', 0.3)
        
        if self.text_model == "gemini":
            return await self._call_gemini(prompt, temperature, max_tokens)
        elif self.text_model == "ollama":
            model_name = self.llm_config.get('ollama_model', 'gemma')
            return await self._call_ollama(prompt, temperature, max_tokens, model_name)
        else:
            raise ValueError(f"Unsupported text generation model: {self.text_model}")
    
    async def _call_gemini(
        self,
        prompt: str,
        temperature: float,
        max_tokens: Optional[int]
    ) -> str:
        """Call Gemini API for text generation"""
        try:
            import google.generativeai as genai
            import asyncio
            
            # Get API key from environment
            api_key = os.getenv(self.model_configs['providers']['gemini']['api_key_env'])
            if not api_key:
                raise ValueError("GEMINI_API_KEY environment variable not set")
            
            # Configure Gemini
            genai.configure(api_key=api_key)
            
            # Get model configuration
            model_name = self.model_configs['providers']['gemini']['model']
            
            # Create model
            model = genai.GenerativeModel(model_name)
            
            # Generate content
            response = model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=temperature,
                    max_output_tokens=max_tokens or 8192
                )
            )
            
            # Add 5-second delay after API call to respect rate limits
            # Free tier: 15 requests/minute = 1 request per 4 seconds minimum
            await asyncio.sleep(5)
            
            return response.text
        
        except Exception as e:
            raise RuntimeError(f"Gemini API error: {str(e)}")
    
    async def _call_ollama(
        self,
        prompt: str,
        temperature: float,
        max_tokens: Optional[int],
        model_name: str = "gemma"
    ) -> str:
        """Call Ollama API for text generation"""
        try:
            base_url = self.model_configs['providers']['ollama']['base_url']
            
            # Get model configuration
            model_config = self.model_configs['providers']['ollama']['models'].get(model_name, {})
            full_model_name = model_config.get('name', model_name)
            
            # Make request to Ollama
            url = f"{base_url}/api/generate"
            payload = {
                "model": full_model_name,
                "prompt": prompt,
                "temperature": temperature,
                "stream": False
            }
            
            response = requests.post(url, json=payload, timeout=120)
            response.raise_for_status()
            
            result = response.json()
            return result.get('response', '')
        
        except Exception as e:
            raise RuntimeError(f"Ollama API error: {str(e)}")
    
    async def generate_embedding(self, text: str) -> list:
        """
        Generate embedding vector for text
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector as list of floats
        """
        try:
            # Use Ollama for embeddings (nomic-embed-text)
            base_url = self.model_configs['providers']['ollama']['base_url']
            model_name = self.model_configs['embedding']['model']
            
            url = f"{base_url}/api/embeddings"
            payload = {
                "model": model_name,
                "prompt": text
            }
            
            response = requests.post(url, json=payload, timeout=30)
            response.raise_for_status()
            
            result = response.json()
            return result.get('embedding', [])
        
        except Exception as e:
            raise RuntimeError(f"Embedding generation error: {str(e)}")
