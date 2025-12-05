# app/api/v1/endpoints/knowledge.py

from fastapi import APIRouter, HTTPException, status, UploadFile, File, Form
from typing import List, Optional
import shutil
from pathlib import Path

from app.services.rag_service import rag_service
from app.services.storage import storage
from app.models.schemas import ErrorResponse


router = APIRouter(prefix="/knowledge", tags=["knowledge"])


# Create uploads directory
UPLOAD_DIR = Path("./data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post(
    "/{bot_id}/upload",
    status_code=status.HTTP_201_CREATED,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}}
)
async def upload_document(
    bot_id: str,
    file: UploadFile = File(...),
    source_name: Optional[str] = Form(None)
):
    """
    Upload a document to the bot's knowledge base.
    
    Supported formats: PDF, DOCX, TXT, MD
    """
    # Check if bot exists
    bot = await storage.get_bot(bot_id)
    if not bot:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Bot not found: {bot_id}"
        )
    
    if not bot.rag_config or not bot.rag_config.enabled:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="RAG is not enabled for this bot"
        )
    
    # Validate file type
    allowed_extensions = {".pdf", ".docx", ".doc", ".txt", ".md"}
    file_extension = Path(file.filename).suffix.lower()
    
    if file_extension not in allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type: {file_extension}. Allowed: {', '.join(allowed_extensions)}"
        )
    
    try:
        # Save uploaded file
        bot_upload_dir = UPLOAD_DIR / bot_id
        bot_upload_dir.mkdir(parents=True, exist_ok=True)
        
        file_path = bot_upload_dir / file.filename
        
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Ingest document
        source_name = source_name or file.filename
        knowledge_source = await rag_service.ingest_document(
            bot_id=bot_id,
            file_path=str(file_path),
            source_name=source_name,
            source_type="file",
            metadata={"original_filename": file.filename}
        )
        
        return {
            "source_id": knowledge_source.source_id,
            "source_name": knowledge_source.source_name,
            "status": knowledge_source.status.value,
            "chunks_count": knowledge_source.chunks_count,
            "message": f"Document uploaded and processed: {knowledge_source.chunks_count} chunks created"
        }
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to process document: {str(e)}"
        )


@router.post(
    "/{bot_id}/text",
    status_code=status.HTTP_201_CREATED,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}}
)
async def add_text(
    bot_id: str,
    source_name: str = Form(...),
    text: str = Form(...)
):
    """
    Add raw text to the bot's knowledge base.
    """
    bot = await storage.get_bot(bot_id)
    if not bot:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Bot not found: {bot_id}"
        )
    
    if not bot.rag_config or not bot.rag_config.enabled:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="RAG is not enabled for this bot"
        )
    
    try:
        knowledge_source = await rag_service.ingest_text(
            bot_id=bot_id,
            text=text,
            source_name=source_name
        )
        
        return {
            "source_id": knowledge_source.source_id,
            "source_name": knowledge_source.source_name,
            "status": knowledge_source.status.value,
            "chunks_count": knowledge_source.chunks_count,
            "message": f"Text added: {knowledge_source.chunks_count} chunks created"
        }
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to process text: {str(e)}"
        )


@router.get(
    "/{bot_id}/sources",
    responses={404: {"model": ErrorResponse}}
)
async def list_sources(bot_id: str):
    """
    List all knowledge sources for a bot.
    """
    bot = await storage.get_bot(bot_id)
    if not bot:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Bot not found: {bot_id}"
        )
    
    return {
        "bot_id": bot_id,
        "rag_enabled": bot.rag_config and bot.rag_config.enabled,
        "total_sources": len(bot.knowledge_sources),
        "sources": [
            {
                "source_id": ks.source_id,
                "source_name": ks.source_name,
                "source_type": ks.source_type,
                "status": ks.status.value,
                "chunks_count": ks.chunks_count,
                "created_at": ks.created_at,
                "error_message": ks.error_message
            }
            for ks in bot.knowledge_sources
        ]
    }


@router.delete(
    "/{bot_id}/sources/{source_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={404: {"model": ErrorResponse}}
)
async def delete_source(bot_id: str, source_id: str):
    """
    Delete a knowledge source from the bot.
    """
    try:
        await rag_service.delete_knowledge_source(bot_id, source_id)
        return None
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )


@router.get(
    "/{bot_id}/stats",
    responses={404: {"model": ErrorResponse}}
)
async def get_knowledge_stats(bot_id: str):
    """
    Get statistics about the bot's knowledge base.
    """
    try:
        stats = await rag_service.get_knowledge_stats(bot_id)
        return stats
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )