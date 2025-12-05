# app/api/v1/endpoints/chat.py

from fastapi import APIRouter, HTTPException, status
from typing import Dict, Any

from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationResponse,
    ErrorResponse
)
from app.core.orchestrator import orchestrator
from app.services.storage import storage


router = APIRouter(prefix="/chat", tags=["chat"])


@router.post(
    "/{bot_id}",
    response_model=ChatResponse,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}}
)
async def send_message(bot_id: str, request: ChatRequest):
    """
    Send a message to the chatbot and get a response.
    
    This endpoint processes the user's message and returns the bot's response.
    If no conversation_id is provided, a new conversation will be created.
    """
    try:
        response = await orchestrator.process_message(
            bot_id=bot_id,
            user_id=request.user_id,
            user_message=request.message,
            conversation_id=request.conversation_id,
            metadata=request.metadata
        )
        
        return ChatResponse(
            conversation_id=response["conversation_id"],
            message_id=response["message_id"],
            bot_response=response["bot_response"],
            timestamp=response["timestamp"],
            metadata=response["metadata"]
        )
    
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to process message: {str(e)}"
        )


@router.get(
    "/{bot_id}/greeting",
    response_model=Dict[str, str],
    responses={404: {"model": ErrorResponse}}
)
async def get_greeting(bot_id: str):
    """
    Get the bot's greeting message.
    
    Useful for initializing conversations in the UI.
    """
    try:
        greeting = await orchestrator.get_greeting(bot_id)
        return {"greeting": greeting}
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )


@router.get(
    "/{bot_id}/conversations/{user_id}",
    response_model=Dict[str, Any],
    responses={404: {"model": ErrorResponse}}
)
async def get_conversations(
    bot_id: str, 
    user_id: str,
    conversation_id: str = None
):
    """
    Get conversation history for a user.
    
    If conversation_id is provided, returns that specific conversation.
    Otherwise, returns list of all conversations for the user.
    """
    try:
        history = await orchestrator.get_conversation_history(
            bot_id=bot_id,
            user_id=user_id,
            conversation_id=conversation_id
        )
        return history
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={404: {"model": ErrorResponse}}
)
async def delete_conversation(conversation_id: str):
    """
    Delete a conversation and all its messages.
    """
    deleted = await storage.delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation not found: {conversation_id}"
        )
    
    return None