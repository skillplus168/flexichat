# app/services/rag_service.py

"""
RAG (Retrieval Augmented Generation) service.
Orchestrates document retrieval and context preparation.
"""

from typing import List, Dict, Any, Optional, Tuple
from langchain_core.documents import Document

from app.models.domain import BotConfiguration, KnowledgeSource, DocumentStatus
from app.services.document_processor import DocumentProcessor
from app.services.vector_store import VectorStoreService
from app.services.storage import storage


class RAGService:
    """
    Main RAG service that handles document ingestion and retrieval.
    """
    
    def __init__(self):
        self.vector_stores: Dict[str, VectorStoreService] = {}
    
    def _get_vector_store(self, bot_config: BotConfiguration) -> VectorStoreService:
        """Get or create vector store for bot"""
        if not bot_config.rag_config or not bot_config.rag_config.enabled:
            raise ValueError("RAG is not enabled for this bot")
        
        bot_id = bot_config.bot_id
        
        # Cache vector store instances
        if bot_id not in self.vector_stores:
            self.vector_stores[bot_id] = VectorStoreService(
                bot_id=bot_id,
                rag_config=bot_config.rag_config
            )
        
        return self.vector_stores[bot_id]
    
    async def ingest_document(
        self,
        bot_id: str,
        file_path: str,
        source_name: str,
        source_type: str = "file",
        metadata: Optional[Dict[str, Any]] = None
    ) -> KnowledgeSource:
        """
        Ingest a document into the bot's knowledge base.
        
        Args:
            bot_id: Bot identifier
            file_path: Path to the document file
            source_name: Name of the source
            source_type: Type of source
            metadata: Additional metadata
        
        Returns:
            KnowledgeSource object with ingestion status
        """
        # Get bot configuration
        bot_config = await storage.get_bot(bot_id)
        if not bot_config:
            raise ValueError(f"Bot not found: {bot_id}")
        
        if not bot_config.rag_config or not bot_config.rag_config.enabled:
            raise ValueError("RAG is not enabled for this bot")
        
        # Create knowledge source
        knowledge_source = KnowledgeSource(
            source_type=source_type,
            source_name=source_name,
            file_path=file_path,
            metadata=metadata or {},
            status=DocumentStatus.PROCESSING
        )
        
        try:
            # Process document
            processor = DocumentProcessor(bot_config.rag_config)
            chunks = processor.process_file(file_path, knowledge_source)
            
            # Get vector store
            vector_store = self._get_vector_store(bot_config)
            
            # Add to vector store
            await vector_store.add_documents(chunks)
            
            # Update knowledge source status
            knowledge_source.status = DocumentStatus.COMPLETED
            knowledge_source.chunks_count = len(chunks)
            
            # Add to bot configuration
            bot_config.knowledge_sources.append(knowledge_source)
            await storage.update_bot(
                bot_id,
                {"knowledge_sources": [ks.model_dump() for ks in bot_config.knowledge_sources]}
            )
            
            return knowledge_source
        
        except Exception as e:
            knowledge_source.status = DocumentStatus.FAILED
            knowledge_source.error_message = str(e)
            raise Exception(f"Document ingestion failed: {str(e)}")
    
    async def ingest_text(
        self,
        bot_id: str,
        text: str,
        source_name: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> KnowledgeSource:
        """
        Ingest raw text into the bot's knowledge base.
        
        Args:
            bot_id: Bot identifier
            text: Raw text content
            source_name: Name of the source
            metadata: Additional metadata
        
        Returns:
            KnowledgeSource object
        """
        bot_config = await storage.get_bot(bot_id)
        if not bot_config:
            raise ValueError(f"Bot not found: {bot_id}")
        
        if not bot_config.rag_config or not bot_config.rag_config.enabled:
            raise ValueError("RAG is not enabled for this bot")
        
        knowledge_source = KnowledgeSource(
            source_type="text",
            source_name=source_name,
            metadata=metadata or {},
            status=DocumentStatus.PROCESSING
        )
        
        try:
            # Process text
            processor = DocumentProcessor(bot_config.rag_config)
            chunks = processor.process_text(text, knowledge_source)
            
            # Get vector store
            vector_store = self._get_vector_store(bot_config)
            
            # Add to vector store
            print(f"  Adding {len(chunks)} chunks to vector store...")
            await vector_store.add_documents(chunks)
            print(f"  ✅ Chunks added")
            
            # Update status
            knowledge_source.status = DocumentStatus.COMPLETED
            knowledge_source.chunks_count = len(chunks)
            
            # Add to bot configuration
            bot_config.knowledge_sources.append(knowledge_source)
            await storage.update_bot(
                bot_id,
                {"knowledge_sources": [ks.model_dump() for ks in bot_config.knowledge_sources]}
            )
            
            return knowledge_source
        
        except Exception as e:
            knowledge_source.status = DocumentStatus.FAILED
            knowledge_source.error_message = str(e)
            raise Exception(f"Text ingestion failed: {str(e)}")
    
    async def retrieve_context(
        self,
        bot_id: str,
        query: str,
        top_k: Optional[int] = None
    ) -> Tuple[List[Document], List[Dict[str, Any]]]:
        """
        Retrieve relevant context for a query.
        
        Args:
            bot_id: Bot identifier
            query: User query
            top_k: Number of results (optional)
        
        Returns:
            Tuple of (documents, sources_metadata)
        """

        print(f"\n📥 RAG RETRIEVE DEBUG:")
        print(f"  Bot ID: {bot_id}")
        print(f"  Query: {query}")

        bot_config = await storage.get_bot(bot_id)
        if not bot_config:
            raise ValueError(f"Bot not found: {bot_id}")
        
        if not bot_config.rag_config or not bot_config.rag_config.enabled:
            print(f"  ❌ RAG not enabled")
            return [], []
        
        try:
            print(f"  Getting vector store...")
            vector_store = self._get_vector_store(bot_config)
            print(f"  ✅ Vector store obtained")
            
            # Search with scores
            print(f"  Searching vector store...")
            results = await vector_store.similarity_search_with_score(
                query=query,
                k=top_k
            )

            print(f"  Raw results: {len(results)} documents")

            if not results:
                return [], []
            
            # Extract documents and prepare sources
            documents = [doc for doc, score in results]
            sources = []
            
            for doc, score in results:
                source_info = {
                    "source_name": doc.metadata.get("source_name", "Unknown"),
                    "chunk_index": doc.metadata.get("chunk_index", 0),
                    "similarity_score": float(score),
                    "content_preview": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
                }
                sources.append(source_info)
            
            return documents, sources
        
        except Exception as e:
            print(f"RAG retrieval error: {str(e)}")
            return [], []
    
    def format_context(self, documents: List[Document]) -> str:
        """
        Format retrieved documents into context string.
        
        Args:
            documents: List of retrieved documents
        
        Returns:
            Formatted context string
        """
        if not documents:
            return ""
        
        context_parts = []
        for i, doc in enumerate(documents, 1):
            source_name = doc.metadata.get("source_name", "Unknown")
            context_parts.append(f"[Source {i}: {source_name}]\n{doc.page_content}\n")
        
        return "\n".join(context_parts)
    
    async def delete_knowledge_source(
        self,
        bot_id: str,
        source_id: str
    ) -> bool:
        """
        Delete a knowledge source from the bot.
        
        Args:
            bot_id: Bot identifier
            source_id: Source identifier
        
        Returns:
            True if successful
        """
        bot_config = await storage.get_bot(bot_id)
        if not bot_config:
            raise ValueError(f"Bot not found: {bot_id}")
        
        try:
            # Delete from vector store
            if bot_config.rag_config and bot_config.rag_config.enabled:
                vector_store = self._get_vector_store(bot_config)
                await vector_store.delete_by_source(source_id)
            
            # Remove from bot configuration
            bot_config.knowledge_sources = [
                ks for ks in bot_config.knowledge_sources
                if ks.source_id != source_id
            ]
            
            await storage.update_bot(
                bot_id,
                {"knowledge_sources": [ks.model_dump() for ks in bot_config.knowledge_sources]}
            )
            
            return True
        
        except Exception as e:
            raise Exception(f"Failed to delete knowledge source: {str(e)}")
    
    async def get_knowledge_stats(self, bot_id: str) -> Dict[str, Any]:
        """
        Get statistics about bot's knowledge base.
        
        Args:
            bot_id: Bot identifier
        
        Returns:
            Statistics dictionary
        """
        bot_config = await storage.get_bot(bot_id)
        if not bot_config:
            raise ValueError(f"Bot not found: {bot_id}")
        
        stats = {
            "bot_id": bot_id,
            "rag_enabled": bot_config.rag_config and bot_config.rag_config.enabled,
            "total_sources": len(bot_config.knowledge_sources),
            "sources_by_status": {},
            "total_chunks": 0
        }
        
        # Count by status
        for source in bot_config.knowledge_sources:
            status = source.status.value
            stats["sources_by_status"][status] = stats["sources_by_status"].get(status, 0) + 1
            stats["total_chunks"] += source.chunks_count
        
        # Get vector store stats
        if bot_config.rag_config and bot_config.rag_config.enabled:
            try:
                vector_store = self._get_vector_store(bot_config)
                vector_stats = await vector_store.get_collection_stats()
                stats["vector_store"] = vector_stats
            except Exception as e:
                stats["vector_store_error"] = str(e)
        
        return stats


# Global RAG service instance
rag_service = RAGService()