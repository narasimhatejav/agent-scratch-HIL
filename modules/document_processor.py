"""
Document Processor Module

Handles multi-format document extraction:
- PDFs: pymupdf4llm (text + images)
- Webpages: trafilatura (clean HTML)
- Images: Ollama gemma3:12b (captions)
- Other: markitdown (fallback)
"""

import sys
from pathlib import Path
from typing import Dict, Any, Optional
import requests


class DocumentProcessor:
    """Process documents from various formats into clean text"""
    
    def __init__(self, ollama_url: str = "http://localhost:11434"):
        self.ollama_url = ollama_url
    
    def process_document(self, file_path: Path) -> Dict[str, Any]:
        """
        Process a document and extract text content
        
        Args:
            file_path: Path to the document
            
        Returns:
            Dictionary with extracted content and metadata
        """
        suffix = file_path.suffix.lower()
        
        try:
            if suffix == '.pdf':
                return self._process_pdf(file_path)
            elif suffix in ['.html', '.htm']:
                return self._process_webpage(file_path)
            elif suffix in ['.jpg', '.jpeg', '.png', '.gif', '.bmp']:
                return self._process_image(file_path)
            elif suffix in ['.md', '.txt']:
                return self._process_text(file_path)
            else:
                # Fallback to markitdown
                return self._process_with_markitdown(file_path)
        
        except Exception as e:
            sys.stderr.write(f"  ⚠️  Error processing {file_path.name}: {e}\n")
            # Fallback to basic text reading
            return self._process_text(file_path)
    
    def _process_pdf(self, file_path: Path) -> Dict[str, Any]:
        """Extract text and images from PDF using pymupdf4llm"""
        try:
            import pymupdf4llm
            
            # Extract markdown from PDF (includes text + image descriptions)
            md_text = pymupdf4llm.to_markdown(str(file_path))
            
            return {
                "content": md_text,
                "format": "pdf",
                "success": True
            }
        
        except ImportError:
            sys.stderr.write("  ⚠️  pymupdf4llm not installed, using basic PDF reading\n")
            return self._process_text(file_path)
        except Exception as e:
            sys.stderr.write(f"  ⚠️  PDF extraction failed: {e}\n")
            return self._process_text(file_path)
    
    def _process_webpage(self, file_path: Path) -> Dict[str, Any]:
        """Extract clean content from HTML using trafilatura"""
        try:
            import trafilatura
            
            html_content = file_path.read_text(encoding='utf-8', errors='ignore')
            text = trafilatura.extract(html_content)
            
            if text:
                return {
                    "content": text,
                    "format": "html",
                    "success": True
                }
            else:
                # Fallback to basic text
                return self._process_text(file_path)
        
        except ImportError:
            sys.stderr.write("  ⚠️  trafilatura not installed, using basic HTML reading\n")
            return self._process_text(file_path)
        except Exception as e:
            sys.stderr.write(f"  ⚠️  HTML extraction failed: {e}\n")
            return self._process_text(file_path)
    
    def _process_image(self, file_path: Path) -> Dict[str, Any]:
        """Generate caption for image using Ollama gemma3:12b"""
        try:
            # Use Ollama vision model to generate caption
            # Note: This requires the image to be base64 encoded
            import base64
            
            with open(file_path, 'rb') as f:
                image_data = base64.b64encode(f.read()).decode('utf-8')
            
            response = requests.post(
                f'{self.ollama_url}/api/generate',
                json={
                    'model': 'gemma3:12b',
                    'prompt': 'Describe this image in detail.',
                    'images': [image_data]
                }
            )
            
            if response.status_code == 200:
                caption = response.json().get('response', '')
                return {
                    "content": f"[Image: {file_path.name}]\n{caption}",
                    "format": "image",
                    "success": True
                }
            else:
                return {
                    "content": f"[Image: {file_path.name}]",
                    "format": "image",
                    "success": False
                }
        
        except Exception as e:
            sys.stderr.write(f"  ⚠️  Image caption generation failed: {e}\n")
            return {
                "content": f"[Image: {file_path.name}]",
                "format": "image",
                "success": False
            }
    
    def _process_text(self, file_path: Path) -> Dict[str, Any]:
        """Read plain text or markdown files"""
        try:
            content = file_path.read_text(encoding='utf-8', errors='ignore')
            return {
                "content": content,
                "format": "text",
                "success": True
            }
        except Exception as e:
            sys.stderr.write(f"  ⚠️  Text reading failed: {e}\n")
            return {
                "content": "",
                "format": "text",
                "success": False
            }
    
    def _process_with_markitdown(self, file_path: Path) -> Dict[str, Any]:
        """Fallback processor using markitdown"""
        try:
            from markitdown import MarkItDown
            
            md = MarkItDown()
            result = md.convert(str(file_path))
            
            return {
                "content": result.text_content,
                "format": "markitdown",
                "success": True
            }
        
        except ImportError:
            sys.stderr.write("  ⚠️  markitdown not installed, using basic text reading\n")
            return self._process_text(file_path)
        except Exception as e:
            sys.stderr.write(f"  ⚠️  MarkItDown conversion failed: {e}\n")
            return self._process_text(file_path)
