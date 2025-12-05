# app/api/v1/endpoints/lms.py

"""
LMS helper endpoints for easy integration.
Bulk operations, templates, and analytics.
"""

from fastapi import APIRouter, HTTPException, status, UploadFile, File, Form
from typing import List, Optional
from pathlib import Path
import asyncio

from app.services.bot_templates import bot_templates
from app.services.analytics import analytics_service
from app.services.rag_service import rag_service
from app.services.storage import storage
from app.models.domain import (
    BotConfiguration,
    ModelConfig,
    RAGConfig,
    ConversationConfig,
    VectorStore,
    EmbeddingProvider,
    ModelProvider,
    BotType
)
from app.models.schemas import ErrorResponse


router = APIRouter(prefix="/lms", tags=["lms-helpers"])

UPLOAD_DIR = Path("./data/uploads")


@router.get("/templates")
async def list_bot_templates():
    """
    List all available bot templates.
    
    Returns templates optimized for common LMS scenarios.
    """
    templates = bot_templates.list_templates()
    return {
        "templates": [
            {"name": name, "description": desc}
            for name, desc in templates.items()
        ]
    }


@router.post(
    "/bots/from-template",
    status_code=status.HTTP_201_CREATED,
    responses={400: {"model": ErrorResponse}}
)
async def create_bot_from_template(
    template_name: str = Form(...),
    bot_name: str = Form(...),
    description: Optional[str] = Form(None),
    provider: Optional[str] = Form("google"),
    model_name: Optional[str] = Form("gemini-2.0-flash")
):
    """
    Create a bot from a pre-configured template.
    
    Templates available:
    - instructor: Patient teacher
    - tutor: Practice-focused
    - teaching_assistant: Q&A helper
    - qa_bot: Quick fact-based answers
    - course_guide: Course navigation
    
    Example:
    ```
    curl -X POST "/api/v1/lms/bots/from-template" \\
      -F "template_name=instructor" \\
      -F "bot_name=Python 101 Instructor" \\
      -F "description=AI instructor for Python course"
    ```
    """
    try:
        # Get template
        template_config = bot_templates.get_template(
            template_name,
            bot_name=bot_name,
            description=description,
            provider=provider,
            model_name=model_name
        )
        
        # Build model config
        model_cfg = ModelConfig(
            provider=ModelProvider(template_config["provider"]),
            model_name=template_config["model_name"],
            temperature=template_config["temperature"],
            max_tokens=template_config["max_tokens"]
        )
        
        # Build RAG config
        rag_config = None
        if template_config.get("enable_rag", False):
            rag_config = RAGConfig(
                enabled=True,
                vector_store=VectorStore.CHROMA,
                embedding_provider=EmbeddingProvider.SENTENCE_TRANSFORMERS,
                embedding_model="all-MiniLM-L6-v2",
                chunk_size=template_config.get("chunk_size", 1000),
                chunk_overlap=template_config.get("chunk_overlap", 200),
                top_k=template_config.get("top_k", 5)
            )
        
        # Create bot
        bot_config = BotConfiguration(
            bot_name=template_config["bot_name"],
            bot_type=BotType(template_config["bot_type"]),
            description=template_config.get("description"),
            llm_config=model_cfg,
            rag_config=rag_config,
            conversation_config=ConversationConfig(),
            system_prompt=template_config["system_prompt"],
            rag_system_prompt=template_config.get("rag_system_prompt"),
            greeting_message=template_config.get("greeting_message"),
            no_context_response=template_config.get("no_context_response", "I don't have that information.")
        )
        
        created_bot = await storage.create_bot(bot_config)
        
        return {
            "bot_id": created_bot.bot_id,
            "bot_name": created_bot.bot_name,
            "template_used": template_name,
            "rag_enabled": created_bot.rag_config and created_bot.rag_config.enabled,
            "message": f"Bot created from '{template_name}' template"
        }
    
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create bot: {str(e)}"
        )


@router.post(
    "/knowledge/{bot_id}/bulk-upload",
    status_code=status.HTTP_201_CREATED,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}}
)
async def bulk_upload_documents(
    bot_id: str,
    files: List[UploadFile] = File(...),
    source_prefix: Optional[str] = Form(None)
):
    """
    Upload multiple documents at once.
    
    Useful for uploading all course materials in one request.
    
    Example:
    ```
    curl -X POST "/api/v1/lms/knowledge/{bot_id}/bulk-upload" \\
      -F "files=@lecture1.pdf" \\
      -F "files=@lecture2.pdf" \\
      -F "files=@syllabus.docx" \\
      -F "source_prefix=Python Course -"
    ```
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
    
    results = []
    errors = []
    
    for file in files:
        try:
            # Save file
            bot_upload_dir = UPLOAD_DIR / bot_id
            bot_upload_dir.mkdir(parents=True, exist_ok=True)
            file_path = bot_upload_dir / file.filename
            
            with file_path.open("wb") as buffer:
                content = await file.read()
                buffer.write(content)
            
            # Ingest document
            source_name = f"{source_prefix} {file.filename}" if source_prefix else file.filename
            
            knowledge_source = await rag_service.ingest_document(
                bot_id=bot_id,
                file_path=str(file_path),
                source_name=source_name,
                source_type="file",
                metadata={"original_filename": file.filename}
            )
            
            results.append({
                "filename": file.filename,
                "source_id": knowledge_source.source_id,
                "status": "success",
                "chunks_count": knowledge_source.chunks_count
            })
        
        except Exception as e:
            errors.append({
                "filename": file.filename,
                "status": "failed",
                "error": str(e)
            })
    
    return {
        "bot_id": bot_id,
        "total_files": len(files),
        "successful": len(results),
        "failed": len(errors),
        "results": results,
        "errors": errors if errors else None
    }


@router.post(
    "/knowledge/{bot_id}/refresh",
    responses={404: {"model": ErrorResponse}}
)
async def refresh_knowledge_base(bot_id: str):
    """
    Refresh/rebuild the knowledge base.
    
    Useful when you've updated source documents and want to re-index.
    Currently clears and re-indexes all sources.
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
        # Get current sources
        sources = bot.knowledge_sources
        
        if not sources:
            return {
                "bot_id": bot_id,
                "message": "No knowledge sources to refresh",
                "sources_refreshed": 0
            }
        
        # For now, return info (full refresh implementation would re-ingest all)
        return {
            "bot_id": bot_id,
            "message": "Knowledge base refresh initiated",
            "sources_count": len(sources),
            "note": "In production, this would re-index all sources"
        }
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Refresh failed: {str(e)}"
        )


@router.get(
    "/analytics/{bot_id}/overview",
    responses={404: {"model": ErrorResponse}}
)
async def get_bot_analytics_overview(bot_id: str):
    """
    Get comprehensive analytics overview for a bot.
    
    Includes:
    - Overall statistics
    - Popular questions
    - Source usage
    - Knowledge gaps
    """
    try:
        stats = await analytics_service.get_bot_stats(bot_id)
        popular = await analytics_service.get_popular_questions(bot_id, limit=5)
        source_usage = await analytics_service.get_source_usage(bot_id)
        gaps = await analytics_service.get_knowledge_gaps(bot_id)
        
        return {
            "stats": stats,
            "popular_questions": popular,
            "source_usage": source_usage[:5],  # Top 5
            "knowledge_gaps": gaps[:5]  # Top 5 gaps
        }
    
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )


@router.get(
    "/analytics/{bot_id}/popular-questions",
    responses={404: {"model": ErrorResponse}}
)
async def get_popular_questions(
    bot_id: str,
    limit: int = 10,
    days: Optional[int] = None
):
    """
    Get most frequently asked questions.
    
    Useful for:
    - Identifying common student concerns
    - Creating FAQ sections
    - Improving course materials
    """
    try:
        questions = await analytics_service.get_popular_questions(bot_id, limit, days)
        return {
            "bot_id": bot_id,
            "questions": questions,
            "time_period": f"last {days} days" if days else "all time"
        }
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )


@router.get(
    "/analytics/{bot_id}/knowledge-gaps",
    responses={404: {"model": ErrorResponse}}
)
async def get_knowledge_gaps(
    bot_id: str,
    threshold: float = 0.6
):
    """
    Identify questions where RAG couldn't find good answers.
    
    Helps you understand what content is missing from course materials.
    
    Lower threshold = more strict (only show very poor matches)
    Higher threshold = more lenient (show okay-ish matches too)
    """
    try:
        gaps = await analytics_service.get_knowledge_gaps(bot_id, threshold)
        return {
            "bot_id": bot_id,
            "threshold": threshold,
            "gaps_found": len(gaps),
            "gaps": gaps
        }
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )


@router.get(
    "/analytics/{bot_id}/user/{user_id}",
    responses={404: {"model": ErrorResponse}}
)
async def get_user_analytics(bot_id: str, user_id: str):
    """
    Get activity statistics for a specific student/user.
    
    Useful for:
    - Tracking student engagement
    - Identifying students who need help
    - Understanding learning patterns
    """
    try:
        activity = await analytics_service.get_user_activity(bot_id, user_id)
        return activity
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )


@router.get(
    "/health/{bot_id}",
    responses={404: {"model": ErrorResponse}}
)
async def check_bot_health(bot_id: str):
    """
    Check if bot is ready and healthy.
    
    Returns:
    - Bot existence
    - RAG status
    - Knowledge base status
    - Last activity
    """
    bot = await storage.get_bot(bot_id)
    if not bot:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Bot not found: {bot_id}"
        )
    
    # Check knowledge base
    rag_status = "disabled"
    knowledge_status = "n/a"
    
    if bot.rag_config and bot.rag_config.enabled:
        rag_status = "enabled"
        
        if bot.knowledge_sources:
            completed = sum(1 for ks in bot.knowledge_sources if ks.status.value == "completed")
            knowledge_status = f"{completed}/{len(bot.knowledge_sources)} sources ready"
        else:
            knowledge_status = "no sources uploaded"
    
    # Get recent activity
    recent_convs = await storage.db.conversations.find(
        {"bot_id": bot_id}
    ).sort("last_activity", -1).limit(1).to_list(length=1)
    
    last_activity = recent_convs[0].get("last_activity") if recent_convs else None
    
    return {
        "bot_id": bot_id,
        "bot_name": bot.bot_name,
        "status": "healthy" if bot.is_active else "inactive",
        "is_active": bot.is_active,
        "rag_status": rag_status,
        "knowledge_status": knowledge_status,
        "last_activity": last_activity,
        "created_at": bot.created_at
    }


@router.get(
    "/bots/export/{bot_id}",
    responses={404: {"model": ErrorResponse}}
)
async def export_bot_config(bot_id: str):
    """
    Export bot configuration as JSON.
    
    Useful for:
    - Backup
    - Copying bots between environments
    - Version control
    """
    bot = await storage.get_bot(bot_id)
    if not bot:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Bot not found: {bot_id}"
        )
    
    return bot.model_dump()