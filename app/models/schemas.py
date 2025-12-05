# app/models/schemas.py

from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
from datetime import datetime
from app.models.domain import BotType, ModelProvider


# Request Schemas
class CreateBotRequest(BaseModel):
    """Request to create a new bot"""
    bot_name: str = Field(..., min_length=1, max_length=100)
    bot_type: BotType
    description: Optional[str] = None
    
    # Model config
    provider: ModelProvider
    model_name: str
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1000, gt=0, le=4000)
    
    # Behavior
    system_prompt: str = Field(..., min_length=10)
    greeting_message: Optional[str] = None
    fallback_response: Optional[str] = None

    # RAG config
    enable_rag: bool = False
    rag_system_prompt: Optional[str] = None
    chunk_size: int = Field(default=1000, ge=100, le=4000)
    chunk_overlap: int = Field(default=200, ge=0, le=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    embedding_model: str = "all-MiniLM-L6-v2"

    # Conversation config
    max_history_length: int = Field(default=10, ge=1, le=50)
    memory_window: int = Field(default=5, ge=1, le=20)
    
    class Config:
        json_schema_extra = {
            "example": {
                "bot_name": "Python Instructor",
                "bot_type": "instructor",
                "description": "Teaches Python programming",
                "provider": "google",
                "model_name": "gemini-2.0-flash",
                "temperature": 0.6,
                "max_tokens": 2000,
                "system_prompt": "You are a patient Python programming instructor. Explain concepts clearly with examples.",
                "greeting_message": "Hi! I'm your Python instructor. What would you like to learn today?",
                "enable_rag": True,
                "rag_system_prompt": "Answer based on the provided course materials. If unsure, say so.",
                "chunk_size": 1000,
                "top_k": 5                
            }
        }


class UpdateBotRequest(BaseModel):
    """Request to update bot configuration"""
    bot_name: Optional[str] = None
    description: Optional[str] = None
    system_prompt: Optional[str] = None
    greeting_message: Optional[str] = None
    is_active: Optional[bool] = None
    
    # Model config updates
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, gt=0, le=4000)


class ChatRequest(BaseModel):
    """Request to send a chat message"""
    message: str = Field(..., min_length=1, max_length=4000)
    user_id: str
    conversation_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    class Config:
        json_schema_extra = {
            "example": {
                "message": "What is a Python list?",
                "user_id": "user_123",
                "conversation_id": "conv_abc123"
            }
        }


# Response Schemas
class BotResponse(BaseModel):
    """Bot configuration response"""
    bot_id: str
    bot_name: str
    bot_type: str
    description: Optional[str]
    provider: str
    model_name: str
    is_active: bool
    created_at: datetime
    updated_at: datetime


class ChatResponse(BaseModel):
    """Chat message response"""
    conversation_id: str
    message_id: str
    bot_response: str
    timestamp: datetime
    sources: Optional[List[Dict[str, Any]]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ConversationResponse(BaseModel):
    """Conversation history response"""
    conversation_id: str
    bot_id: str
    user_id: str
    message_count: int
    started_at: datetime
    last_activity: datetime
    messages: List[Dict[str, Any]]


class ErrorResponse(BaseModel):
    """Error response"""
    error: str
    detail: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)