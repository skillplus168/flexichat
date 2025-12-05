# app/core/conversation.py

from typing import List, Dict, Optional
from app.models.domain import Conversation, Message, ConversationConfig


class ConversationManager:
    """
    Manages conversation context and history.
    Handles memory window and message formatting.
    """
    
    def __init__(self):
        pass
    
    def get_conversation_context(
        self, 
        conversation: Conversation,
        config: ConversationConfig
    ) -> List[Dict[str, str]]:
        """
        Get conversation history for LLM context.
        Applies memory window to limit context size.
        
        Args:
            conversation: Full conversation object
            config: Conversation configuration
        
        Returns:
            List of messages in format [{"role": "user", "content": "..."}]
        """
        if not config.enable_memory or not conversation.messages:
            return []
        
        # Get recent messages based on memory window
        recent_messages = conversation.messages[-config.memory_window * 2:]
        
        # Format for LLM
        formatted_messages = []
        for msg in recent_messages:
            if msg.role in ["user", "assistant"]:
                formatted_messages.append({
                    "role": msg.role,
                    "content": msg.content
                })
        
        return formatted_messages
    
    def should_truncate_history(
        self,
        conversation: Conversation,
        config: ConversationConfig
    ) -> bool:
        """Check if conversation history should be truncated"""
        return len(conversation.messages) > config.max_history_length * 2
    
    def truncate_history(
        self,
        conversation: Conversation,
        config: ConversationConfig
    ) -> Conversation:
        """
        Truncate old messages to keep conversation manageable.
        Keeps most recent messages based on max_history_length.
        """
        if self.should_truncate_history(conversation, config):
            # Keep only recent messages
            keep_count = config.max_history_length * 2
            conversation.messages = conversation.messages[-keep_count:]
        
        return conversation
    
    def create_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict] = None
    ) -> Message:
        """Create a new message object"""
        return Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            metadata=metadata or {}
        )
    
    def validate_message(self, content: str) -> bool:
        """Validate message content"""
        if not content or not content.strip():
            return False
        if len(content) > 4000:
            return False
        return True


# Global conversation manager instance
conversation_manager = ConversationManager()