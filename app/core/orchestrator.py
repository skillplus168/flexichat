# app/core/orchestrator.py

from typing import Optional, Dict, Any
from datetime import datetime

from app.core.llm_service import llm_service
from app.core.conversation import conversation_manager
from app.services.storage import storage
from app.services.rag_service import rag_service
from app.models.domain import Message


class ChatbotOrchestrator:
    """
    Main orchestrator that coordinates all chatbot operations.
    Handles the complete flow from user message to bot response.
    """
    
    def __init__(self):
        self.llm_service = llm_service
        self.conversation_manager = conversation_manager
        self.storage = storage
        self.rag_service = rag_service
    
    async def process_message(
        self,
        bot_id: str,
        user_id: str,
        user_message: str,
        conversation_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Process user message and generate bot response.
        
        Args:
            bot_id: Bot identifier
            user_id: User identifier
            user_message: User's message content
            conversation_id: Optional existing conversation ID
            metadata: Optional metadata
        
        Returns:
            Dict containing response and conversation info
        """
        
        # 1. Validate message
        if not self.conversation_manager.validate_message(user_message):
            raise ValueError("Invalid message content")
        
        # 2. Load bot configuration
        bot_config = await self.storage.get_bot(bot_id)
        if not bot_config:
            raise ValueError(f"Bot not found: {bot_id}")
        
        if not bot_config.is_active:
            raise ValueError(f"Bot is not active: {bot_id}")
        
        # 3. Get or create conversation
        conversation = await self.storage.get_or_create_conversation(
            bot_id=bot_id,
            user_id=user_id,
            conversation_id=conversation_id
        )
        
        # 4. Create user message
        user_msg = self.conversation_manager.create_message(
            conversation_id=conversation.conversation_id,
            role="user",
            content=user_message,
            metadata=metadata
        )
        
        # 5. Add user message to conversation
        await self.storage.add_message(conversation.conversation_id, user_msg)
        conversation.messages.append(user_msg)
        
        # 6. Get conversation context (history)
        conversation_history = self.conversation_manager.get_conversation_context(
            conversation=conversation,
            config=bot_config.conversation_config
        )

        # 6.5. RAG: Retrieve relevant context if enabled
        rag_context = ""
        sources = []


        print(f"\n🔍 RAG DEBUG:")
        print(f"  Bot ID: {bot_id}")
        print(f"  RAG Config exists: {bot_config.rag_config is not None}")
        print(f"  RAG Enabled: {bot_config.rag_config.enabled if bot_config.rag_config else False}")

        if bot_config.rag_config and bot_config.rag_config.enabled:
            print(f"  ✅ RAG is enabled, attempting retrieval...")
            try:
                documents, sources = await self.rag_service.retrieve_context(
                    bot_id=bot_id,
                    query=user_message
                )
                print(f"  Documents found: {len(documents)}")
                print(f"  Sources found: {len(sources)}")
                if documents:
                    rag_context = self.rag_service.format_context(documents)
                    print(f"  Context length: {len(rag_context)} chars")
                else:
                    print(f"  ⚠️  No documents retrieved!")                    
            except Exception as e:
                print(f"RAG retrieval failed: {str(e)}")
        # Continue without RAG 

        # 7. Prepare system prompt with RAG context
        system_prompt = bot_config.system_prompt
        
        if rag_context and bot_config.rag_system_prompt:
            # Use RAG-specific system prompt with context
            system_prompt = f"{bot_config.rag_system_prompt}\n\nContext:\n{rag_context}"
        elif rag_context:
            # Append context to regular system prompt
            system_prompt = f"{system_prompt}\n\nUse the following context to answer the question:\n{rag_context}"

        # 7. Generate response using LLM
        try:
            bot_response_content = await self.llm_service.generate_with_retry(
                config=bot_config.llm_config,
                system_prompt=bot_config.system_prompt,
                conversation_history=conversation_history,
                user_message=user_message,
                max_retries=3
            )
        except Exception as e:
            # Use fallback response on error
            bot_response_content = bot_config.fallback_response
            print(f"LLM error: {str(e)}")
        
        # 8. Create assistant message
        assistant_msg = self.conversation_manager.create_message(
            conversation_id=conversation.conversation_id,
            role="assistant",
            content=bot_response_content,
            metadata={
                "model": bot_config.llm_config.model_name,
                "rag_enabled": bot_config.rag_config and bot_config.rag_config.enabled,
                "sources_count": len(sources) if sources else 0                
                }
        )
        if sources:
            assistant_msg.sources = sources
            print(f"  📎 Sources attached to message: {len(sources)}")
            print(f"  Assistant message sources field: {assistant_msg.sources}")
        else:
            print(f"  ⚠️  No sources to attach")
            
        # 9. Add assistant message to conversation
        print(f"  Saving message to MongoDB...")
        await self.storage.add_message(conversation.conversation_id, assistant_msg)
        print(f"  ✅ Message saved")
        
        # 10. Check if history needs truncation
        if self.conversation_manager.should_truncate_history(
            conversation, 
            bot_config.conversation_config
        ):
            # Note: In production, you might want to archive old messages
            # instead of deleting them
            pass
        
        # 11. Return response
        return {
            "conversation_id": conversation.conversation_id,
            "message_id": assistant_msg.message_id,
            "bot_response": bot_response_content,
            "timestamp": assistant_msg.timestamp,
            "metadata": {
                "model": bot_config.llm_config.model_name,
                "provider": bot_config.llm_config.provider.value
            }
        }
    
    async def get_greeting(self, bot_id: str) -> str:
        """Get bot's greeting message"""
        bot_config = await self.storage.get_bot(bot_id)
        if not bot_config:
            raise ValueError(f"Bot not found: {bot_id}")
        
        return bot_config.greeting_message or "Hello! How can I help you?"
    
    async def get_conversation_history(
        self,
        bot_id: str,
        user_id: str,
        conversation_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Get conversation history"""
        if conversation_id:
            conversation = await self.storage.get_conversation(conversation_id)
            if not conversation:
                raise ValueError(f"Conversation not found: {conversation_id}")
            
            return {
                "conversation_id": conversation.conversation_id,
                "bot_id": conversation.bot_id,
                "user_id": conversation.user_id,
                "message_count": len(conversation.messages),
                "started_at": conversation.started_at,
                "last_activity": conversation.last_activity,
                "messages": [
                    {
                        "role": msg.role,
                        "content": msg.content,
                        "timestamp": msg.timestamp
                    }
                    for msg in conversation.messages
                ]
            }
        else:
            # Get all conversations for user
            conversations = await self.storage.get_user_conversations(
                bot_id=bot_id,
                user_id=user_id
            )
            
            return {
                "bot_id": bot_id,
                "user_id": user_id,
                "conversations": [
                    {
                        "conversation_id": conv.conversation_id,
                        "message_count": len(conv.messages),
                        "started_at": conv.started_at,
                        "last_activity": conv.last_activity
                    }
                    for conv in conversations
                ]
            }


# Global orchestrator instance
orchestrator = ChatbotOrchestrator()