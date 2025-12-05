# app/api/v1/endpoints/router.py

from fastapi import APIRouter, HTTPException, status
from typing import List

from app.models.schemas import (
    CreateBotRequest, 
    UpdateBotRequest, 
    BotResponse,
    ErrorResponse
)
from app.models.domain import (
    BotConfiguration, 
    ModelConfig,
    ConversationConfig,
    RAGConfig,
    VectorStore,
    EmbeddingProvider    
)
from app.services.storage import storage


router = APIRouter(prefix="/bots", tags=["bots"])


@router.post(
    "",
    response_model=BotResponse,
    status_code=status.HTTP_201_CREATED,
    responses={400: {"model": ErrorResponse}}
)
async def create_bot(request: CreateBotRequest):
    """
    Create a new chatbot configuration.
    
    This endpoint creates a new bot with specified configuration including
    model settings, system prompt, and conversation behavior.
    """
    try:
        # Build model config
        model_cfg = ModelConfig(
            provider=request.provider,
            model_name=request.model_name,
            temperature=request.temperature,
            max_tokens=request.max_tokens
        )
        
        # Build conversation config
        conversation_config = ConversationConfig(
            max_history_length=request.max_history_length,
            memory_window=request.memory_window
        )

        # Build RAG config if enabled
        rag_config = None
        if request.enable_rag:
            rag_config = RAGConfig(
                enabled=True,
                vector_store=VectorStore.CHROMA,
                embedding_provider=EmbeddingProvider.SENTENCE_TRANSFORMERS,
                embedding_model=request.embedding_model,
                chunk_size=request.chunk_size,
                chunk_overlap=request.chunk_overlap,
                top_k=request.top_k
            )

        # Create bot configuration
        bot_config = BotConfiguration(
            bot_name=request.bot_name,
            bot_type=request.bot_type,
            description=request.description,
            llm_config=model_cfg,
            rag_config=rag_config,
            conversation_config=conversation_config,
            system_prompt=request.system_prompt,
            rag_system_prompt=request.rag_system_prompt,
            greeting_message=request.greeting_message,
            fallback_response=request.fallback_response or "I'm not sure how to help with that."
        )

        # DEBUG: Print to check
        print(f"DEBUG: RAG Config = {bot_config.rag_config}")
        print(f"DEBUG: RAG Enabled = {bot_config.rag_config.enabled if bot_config.rag_config else 'None'}")
                
        # Save to database
        created_bot = await storage.create_bot(bot_config)
        
        return BotResponse(
            bot_id=created_bot.bot_id,
            bot_name=created_bot.bot_name,
            bot_type=created_bot.bot_type.value,
            description=created_bot.description,
            provider=created_bot.llm_config.provider.value,
            model_name=created_bot.llm_config.model_name,
            is_active=created_bot.is_active,
            created_at=created_bot.created_at,
            updated_at=created_bot.updated_at
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )


@router.get(
    "/{bot_id}",
    response_model=BotResponse,
    responses={404: {"model": ErrorResponse}}
)
async def get_bot(bot_id: str):
    """
    Get bot configuration by ID.
    """
    bot = await storage.get_bot(bot_id)
    if not bot:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Bot not found: {bot_id}"
        )
    
    return BotResponse(
        bot_id=bot.bot_id,
        bot_name=bot.bot_name,
        bot_type=bot.bot_type.value,
        description=bot.description,
        provider=bot.llm_config.provider.value,
        model_name=bot.llm_config.model_name,
        is_active=bot.is_active,
        created_at=bot.created_at,
        updated_at=bot.updated_at
    )


@router.put(
    "/{bot_id}",
    response_model=BotResponse,
    responses={404: {"model": ErrorResponse}}
)
async def update_bot(bot_id: str, request: UpdateBotRequest):
    """
    Update bot configuration.
    
    Only provided fields will be updated.
    """
    # Build updates dict
    updates = {}
    if request.bot_name is not None:
        updates["bot_name"] = request.bot_name
    if request.description is not None:
        updates["description"] = request.description
    if request.system_prompt is not None:
        updates["system_prompt"] = request.system_prompt
    if request.greeting_message is not None:
        updates["greeting_message"] = request.greeting_message
    if request.is_active is not None:
        updates["is_active"] = request.is_active
    
    # Update model config fields
    if request.temperature is not None:
        updates["llm_config.temperature"] = request.temperature
    if request.max_tokens is not None:
        updates["llm_config.max_tokens"] = request.max_tokens
    
    if not updates:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No updates provided"
        )
    
    updated_bot = await storage.update_bot(bot_id, updates)
    if not updated_bot:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Bot not found: {bot_id}"
        )
    
    return BotResponse(
        bot_id=updated_bot.bot_id,
        bot_name=updated_bot.bot_name,
        bot_type=updated_bot.bot_type.value,
        description=updated_bot.description,
        provider=updated_bot.llm_config.provider.value,
        model_name=updated_bot.llm_config.model_name,
        is_active=updated_bot.is_active,
        created_at=updated_bot.created_at,
        updated_at=updated_bot.updated_at
    )


@router.delete(
    "/{bot_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={404: {"model": ErrorResponse}}
)
async def delete_bot(bot_id: str):
    """
    Delete bot configuration.
    
    This will not delete associated conversations.
    """
    deleted = await storage.delete_bot(bot_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Bot not found: {bot_id}"
        )
    
    return None


@router.get(
    "",
    response_model=List[BotResponse]
)
async def list_bots(skip: int = 0, limit: int = 10):
    """
    List all bot configurations.
    """
    bots = await storage.list_bots(skip=skip, limit=limit)
    
    return [
        BotResponse(
            bot_id=bot.bot_id,
            bot_name=bot.bot_name,
            bot_type=bot.bot_type.value,
            description=bot.description,
            provider=bot.llm_config.provider.value,
            model_name=bot.llm_config.model_name,
            is_active=bot.is_active,
            created_at=bot.created_at,
            updated_at=bot.updated_at
        )
        for bot in bots
    ]