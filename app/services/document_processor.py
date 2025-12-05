# app/services/document_processor.py

"""
Document processing service for RAG.
Handles loading, chunking, and preparing documents for embedding.
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    UnstructuredMarkdownLoader
)
from langchain_core.documents import Document

from app.models.domain import RAGConfig, KnowledgeSource


class DocumentProcessor:
    """
    Process documents for RAG ingestion.
    Supports multiple file formats and chunking strategies.
    """
    
    def __init__(self, rag_config: RAGConfig):
        self.rag_config = rag_config
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=rag_config.chunk_size,
            chunk_overlap=rag_config.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def load_document(self, file_path: str, source_type: str) -> List[Document]:
        """
        Load document based on file type.
        
        Args:
            file_path: Path to the document file
            source_type: Type of document (pdf, docx, txt, etc.)
        
        Returns:
            List of Document objects
        """
        file_path_obj = Path(file_path)
        
        if not file_path_obj.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Determine loader based on file extension
        extension = file_path_obj.suffix.lower()
        
        try:
            if extension == ".pdf":
                loader = PyPDFLoader(file_path)
            elif extension in [".docx", ".doc"]:
                loader = Docx2txtLoader(file_path)
            elif extension == ".txt":
                loader = TextLoader(file_path)
            elif extension in [".md", ".markdown"]:
                loader = UnstructuredMarkdownLoader(file_path)
            else:
                raise ValueError(f"Unsupported file type: {extension}")
            
            documents = loader.load()
            return documents
        
        except Exception as e:
            raise Exception(f"Failed to load document: {str(e)}")
    
    def chunk_documents(
        self, 
        documents: List[Document],
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Split documents into chunks.
        
        Args:
            documents: List of Document objects to chunk
            metadata: Additional metadata to add to chunks
        
        Returns:
            List of chunked Document objects
        """
        chunks = self.text_splitter.split_documents(documents)
        
        # Add additional metadata to chunks
        if metadata:
            for chunk in chunks:
                chunk.metadata.update(metadata)
        
        # Add unique ID to each chunk
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = f"chunk_{uuid.uuid4().hex[:8]}"
            chunk.metadata["chunk_index"] = i
        
        return chunks
    
    def process_file(
        self,
        file_path: str,
        knowledge_source: KnowledgeSource
    ) -> List[Document]:
        """
        Complete processing pipeline for a file.
        
        Args:
            file_path: Path to file
            knowledge_source: KnowledgeSource object with metadata
        
        Returns:
            List of processed document chunks
        """
        # Load document
        documents = self.load_document(file_path, knowledge_source.source_type)
        
        # Prepare metadata
        metadata = {
            "source_id": knowledge_source.source_id,
            "source_name": knowledge_source.source_name,
            "source_type": knowledge_source.source_type,
            **knowledge_source.metadata
        }
        
        # Chunk documents
        chunks = self.chunk_documents(documents, metadata)
        
        return chunks
    
    def process_text(
        self,
        text: str,
        knowledge_source: KnowledgeSource
    ) -> List[Document]:
        """
        Process raw text input.
        
        Args:
            text: Raw text content
            knowledge_source: KnowledgeSource object with metadata
        
        Returns:
            List of processed document chunks
        """
        # Create a document from text
        document = Document(
            page_content=text,
            metadata={
                "source_id": knowledge_source.source_id,
                "source_name": knowledge_source.source_name,
                "source_type": knowledge_source.source_type,
                **knowledge_source.metadata
            }
        )
        
        # Chunk the document
        chunks = self.text_splitter.split_documents([document])
        
        # Add chunk metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = f"chunk_{uuid.uuid4().hex[:8]}"
            chunk.metadata["chunk_index"] = i
        
        return chunks
    
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for text.
        Simple estimation: ~4 characters per token.
        """
        return len(text) // 4
    
    def validate_document_size(self, file_path: str, max_size_mb: int = 50) -> bool:
        """
        Check if document size is within limits.
        
        Args:
            file_path: Path to file
            max_size_mb: Maximum allowed size in MB
        
        Returns:
            True if valid, False otherwise
        """
        file_size = Path(file_path).stat().st_size
        max_size_bytes = max_size_mb * 1024 * 1024
        return file_size <= max_size_bytes


class ChunkingStrategy:
    """
    Different chunking strategies for various document types.
    """
    
    @staticmethod
    def get_splitter(strategy: str, chunk_size: int, chunk_overlap: int):
        """Get text splitter based on strategy"""
        
        if strategy == "recursive":
            return RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len,
                separators=["\n\n", "\n", ". ", " ", ""]
            )
        
        elif strategy == "fixed":
            return RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len,
                separators=[""]
            )
        
        elif strategy == "semantic":
            # Semantic chunking - split by paragraphs/sections
            return RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len,
                separators=["\n\n\n", "\n\n", "\n", ". ", " "]
            )
        
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")