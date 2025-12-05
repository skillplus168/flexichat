# app/services/vector_store.py

"""
Vector store service for RAG.
Handles embedding generation and similarity search.
"""

from typing import List, Dict, Any, Optional
from pathlib import Path

from langchain_core.documents import Document
from langchain_chroma import Chroma
# from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings

from app.models.domain import RAGConfig, EmbeddingProvider
from app.config import settings
import time

class VectorStoreService:
    """
    Manages vector store operations for document embeddings.
    Supports multiple embedding providers and vector stores.
    """
    
    def __init__(self, bot_id: str, rag_config: RAGConfig):
        self.bot_id = bot_id
        self.rag_config = rag_config
        self.embeddings = self._get_embeddings()
        self.vector_store = None
        self._initialize_vector_store()
    
    def _get_embeddings(self):
        """Get embedding model based on configuration"""
        
        if self.rag_config.embedding_provider == EmbeddingProvider.OPENAI:
            if not settings.openai_api_key:
                raise ValueError("OpenAI API key not configured")
            
            return OpenAIEmbeddings(
                model="text-embedding-3-small",
                api_key=settings.openai_api_key
            )
        
        elif self.rag_config.embedding_provider == EmbeddingProvider.SENTENCE_TRANSFORMERS:
            # Use HuggingFace sentence transformers (local, free)
            print(f"Loading embedding model: {self.rag_config.embedding_model}")
            start_time = time.time()

            model_name = f"sentence-transformers/{self.rag_config.embedding_model}"
            embeddings = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            elapsed = time.time() - start_time
            print(f"✅ Model loaded in {elapsed:.2f} seconds")
            return embeddings
        
        elif self.rag_config.embedding_provider == EmbeddingProvider.HUGGINGFACE:
            return HuggingFaceEmbeddings(
                model_name=self.rag_config.embedding_model,
                model_kwargs={'device': 'cpu'}
            )
        
        else:
            raise ValueError(f"Unsupported embedding provider: {self.rag_config.embedding_provider}")
    
    def _initialize_vector_store(self):
        """Initialize vector store based on configuration"""
        
        if self.rag_config.vector_store.value == "chroma":
            # Use Chroma with persistent storage
            persist_directory = f"./data/chroma/{self.bot_id}"
            Path(persist_directory).mkdir(parents=True, exist_ok=True)
            
            self.vector_store = Chroma(
                collection_name=f"bot_{self.bot_id}",
                embedding_function=self.embeddings,
                persist_directory=persist_directory
            )
            
            print(f"Initializing Chroma:")
            print(f"  Collection: bot_{self.bot_id}")
            print(f"  Directory: {persist_directory}")            
        
        else:
            raise ValueError(f"Unsupported vector store: {self.rag_config.vector_store}")
    
    async def add_documents(
        self, 
        documents: List[Document],
        batch_size: int = 100
    ) -> List[str]:
        """
        Add documents to vector store.
        
        Args:
            documents: List of Document objects to add
            batch_size: Number of documents to process at once
        
        Returns:
            List of document IDs
        """
        if not documents:
            return []
        
        try:
            # Process in batches to avoid memory issues
            all_ids = []
            for i in range(0, len(documents), batch_size):
                batch = documents[i:i + batch_size]
                ids = self.vector_store.add_documents(batch)
                all_ids.extend(ids)
            
            return all_ids
        
        except Exception as e:
            raise Exception(f"Failed to add documents to vector store: {str(e)}")
    
    async def similarity_search(
        self,
        query: str,
        k: Optional[int] = None,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Search for similar documents.
        
        Args:
            query: Query text
            k: Number of results to return (uses config default if None)
            filter_metadata: Metadata filters
        
        Returns:
            List of relevant Document objects
        """
        k = k or self.rag_config.top_k    

        try:
            if filter_metadata:
                results = self.vector_store.similarity_search(
                    query,
                    k=k,
                    filter=filter_metadata
                )
            else:
                results = self.vector_store.similarity_search(query, k=k)
            
            return results
        
        except Exception as e:
            raise Exception(f"Similarity search failed: {str(e)}")
    
    async def similarity_search_with_score(
        self,
        query: str,
        k: Optional[int] = None,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[tuple[Document, float]]:
        """
        Search with similarity scores.
        
        Args:
            query: Query text
            k: Number of results
            filter_metadata: Metadata filters
        
        Returns:
            List of (Document, score) tuples
        """
        k = k or self.rag_config.top_k

        print(f"\n🔎 VECTOR STORE SEARCH:")
        print(f"  Query: {query}")
        print(f"  K: {k}")
        print(f"  Threshold: {self.rag_config.similarity_threshold}")

        # Check if vector store has any documents
        try:
            collection_count = self.vector_store._collection.count()
            print(f"  Documents in collection: {collection_count}")
        except Exception as e:
            print(f"  Could not count documents: {e}")

        try:
            if filter_metadata:
                results = self.vector_store.similarity_search_with_score(
                    query,
                    k=k,
                    filter=filter_metadata
                )
            else:
                results = self.vector_store.similarity_search_with_score(query, k=k)
            
            print(f"  Results before filtering: {len(results)}")
            
            # Filter by similarity threshold
            filtered_results = [
                (doc, score) for doc, score in results
                if score >= self.rag_config.similarity_threshold
            ]
            
            return filtered_results
        
        except Exception as e:
            raise Exception(f"Similarity search with score failed: {str(e)}")
    
    async def delete_by_source(self, source_id: str) -> bool:
        """
        Delete all documents from a specific source.
        
        Args:
            source_id: Source identifier
        
        Returns:
            True if successful
        """
        try:
            # Chroma deletion by metadata filter
            self.vector_store.delete(
                where={"source_id": source_id}
            )
            return True
        
        except Exception as e:
            raise Exception(f"Failed to delete documents: {str(e)}")
    
    async def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store collection.
        
        Returns:
            Dictionary with collection stats
        """
        try:
            collection = self.vector_store._collection
            count = collection.count()
            
            return {
                "document_count": count,
                "bot_id": self.bot_id,
                "embedding_model": self.rag_config.embedding_model,
                "vector_store": self.rag_config.vector_store.value
            }
        
        except Exception as e:
            return {
                "error": str(e),
                "bot_id": self.bot_id
            }
    
    def clear_collection(self) -> bool:
        """
        Clear all documents from the collection.
        Use with caution!
        
        Returns:
            True if successful
        """
        try:
            # Delete the entire collection
            self.vector_store.delete_collection()
            # Reinitialize
            self._initialize_vector_store()
            return True
        
        except Exception as e:
            raise Exception(f"Failed to clear collection: {str(e)}")


class EmbeddingCache:
    """
    Cache for embeddings to avoid recomputation.
    Simple in-memory cache for now.
    """
    
    def __init__(self, max_size: int = 1000):
        self.cache: Dict[str, List[float]] = {}
        self.max_size = max_size
    
    def get(self, text: str) -> Optional[List[float]]:
        """Get cached embedding"""
        return self.cache.get(text)
    
    def set(self, text: str, embedding: List[float]):
        """Cache embedding"""
        if len(self.cache) >= self.max_size:
            # Simple FIFO eviction
            first_key = next(iter(self.cache))
            del self.cache[first_key]
        
        self.cache[text] = embedding
    
    def clear(self):
        """Clear cache"""
        self.cache.clear()