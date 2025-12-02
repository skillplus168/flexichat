from fastapi import APIRouter

from app.api.v1.endpoints import bot, chat


api_router = APIRouter(prefix="/api/v1")

# Include all endpoint routers
api_router.include_router(bot.router)
api_router.include_router(chat.router)