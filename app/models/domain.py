from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List, Literal
from datetime import datetime
from enum import Enum
import uuid


class ModelProvider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    COHERE = "cohere"
    HUGGINGFACE = "huggingface"
    GOOGLE = "google"

class BotType(str, Enum):
    SALES = "sales"
    INSTRUCTOR = "instructor"
    SUPPORT = "support"
    GENERAL = "general"


class ModelConfig(BaseModel):
    """LLM model configuration"""
    provider: ModelProvider
    model_name: str
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1000, gt=0, le=4000)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    
    class Config:
        json_schema_extra = {
            "example": {
                "provider": "openai",
                "model_name": "gpt-4",
                "temperature": 0.7,
                "max_tokens": 1500
            }
        }


class ConversationConfig(BaseModel):
    """Conversation behavior configuration"""
    max_history_length: int = Field(default=10, ge=1, le=50)
    enable_memory: bool = True
    memory_window: int = Field(default=5, ge=1, le=20)
    
    class Config:
        json_schema_extra = {
            "example": {
                "max_history_length": 10,
                "enable_memory": True,
                "memory_window": 5
            }
        }


class BotConfiguration(BaseModel):
    """Complete bot configuration"""
    bot_id: str = Field(default_factory=lambda: f"bot_{uuid.uuid4().hex[:8]}")
    bot_name: str
    bot_type: BotType
    description: Optional[str] = None
    
    # Core configuration
    llm_config: ModelConfig
    conversation_config: ConversationConfig = Field(default_factory=ConversationConfig)
    
    # Behavior
    system_prompt: str
    greeting_message: Optional[str] = "Hello! How can I help you today?"
    fallback_response: str = "I'm not sure how to help with that. Could you rephrase your question?"
    
    # Constraints
    allowed_topics: Optional[List[str]] = None
    forbidden_topics: Optional[List[str]] = None
    
    # Metadata
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    is_active: bool = True
    
    class Config:
        json_schema_extra = {
            "example": {
                "bot_name": "Sales Assistant",
                "bot_type": "sales",
                "description": "Helpful assistant for product sales",
                "llm_config": {
                    "provider": "openai",
                    "model_name": "gpt-4",
                    "temperature": 0.7,
                    "max_tokens": 1500
                },
                "system_prompt": "You are a helpful sales assistant. Be professional and friendly.",
                "greeting_message": "Hi! I'm here to help you find the perfect product."
            }
        }


class Message(BaseModel):
    """Chat message"""
    message_id: str = Field(default_factory=lambda: f"msg_{uuid.uuid4().hex}")
    conversation_id: str
    role: Literal["user", "assistant", "system"]
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class Conversation(BaseModel):
    """Conversation context"""
    conversation_id: str = Field(default_factory=lambda: f"conv_{uuid.uuid4().hex}")
    bot_id: str
    user_id: str
    messages: List[Message] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    started_at: datetime = Field(default_factory=datetime.utcnow)
    last_activity: datetime = Field(default_factory=datetime.utcnow)
    is_active: bool = True