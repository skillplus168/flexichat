# app/services/storage.py

from pymongo import AsyncMongoClient, ASCENDING
from typing import Optional, List
from datetime import datetime

from app.models.domain import BotConfiguration, Conversation, Message
from app.config import settings


class StorageService:
    """MongoDB storage service for bot configurations and conversations using PyMongo Async"""
    
    def __init__(self):
        self.client: Optional[AsyncMongoClient] = None
        self.db = None
    
    async def connect(self):
        """Connect to MongoDB"""
        self.client = AsyncMongoClient(settings.mongodb_url)
        self.db = self.client[settings.mongodb_db_name]
        
        # Create indexes
        await self.db.bot_configurations.create_index("bot_id", unique=True)
        await self.db.conversations.create_index([("bot_id", ASCENDING), ("user_id", ASCENDING)])
        await self.db.conversations.create_index("conversation_id", unique=True)
    
    async def disconnect(self):
        """Disconnect from MongoDB"""
        if self.client:
            self.client.close()
    
    # Bot Configuration Methods
    async def create_bot(self, bot: BotConfiguration) -> BotConfiguration:
        """Create a new bot configuration"""
        bot_dict = bot.model_dump()
        await self.db.bot_configurations.insert_one(bot_dict)
        return bot
    
    async def get_bot(self, bot_id: str) -> Optional[BotConfiguration]:
        """Get bot configuration by ID"""
        bot_dict = await self.db.bot_configurations.find_one({"bot_id": bot_id})
        if bot_dict:
            bot_dict.pop("_id", None)
            return BotConfiguration(**bot_dict)
        return None
    
    async def update_bot(self, bot_id: str, updates: dict) -> Optional[BotConfiguration]:
        """Update bot configuration"""
        updates["updated_at"] = datetime.utcnow()
        result = await self.db.bot_configurations.update_one(
            {"bot_id": bot_id},
            {"$set": updates}
        )
        if result.modified_count > 0:
            return await self.get_bot(bot_id)
        return None
    
    async def delete_bot(self, bot_id: str) -> bool:
        """Delete bot configuration"""
        result = await self.db.bot_configurations.delete_one({"bot_id": bot_id})
        return result.deleted_count > 0
    
    async def list_bots(self, skip: int = 0, limit: int = 10) -> List[BotConfiguration]:
        """List all bot configurations"""
        cursor = self.db.bot_configurations.find().skip(skip).limit(limit)
        bots = []
        async for bot_dict in cursor:
            bot_dict.pop("_id", None)
            bots.append(BotConfiguration(**bot_dict))
        return bots
    
    # Conversation Methods
    async def create_conversation(self, conversation: Conversation) -> Conversation:
        """Create a new conversation"""
        conv_dict = conversation.model_dump()
        await self.db.conversations.insert_one(conv_dict)
        return conversation
    
    async def get_conversation(self, conversation_id: str) -> Optional[Conversation]:
        """Get conversation by ID"""
        conv_dict = await self.db.conversations.find_one({"conversation_id": conversation_id})
        if conv_dict:
            conv_dict.pop("_id", None)
            return Conversation(**conv_dict)
        return None
    
    async def get_or_create_conversation(
        self, 
        bot_id: str, 
        user_id: str, 
        conversation_id: Optional[str] = None
    ) -> Conversation:
        """Get existing conversation or create new one"""
        if conversation_id:
            conversation = await self.get_conversation(conversation_id)
            if conversation:
                return conversation
        
        # Create new conversation
        conversation = Conversation(bot_id=bot_id, user_id=user_id)
        return await self.create_conversation(conversation)
    
    async def add_message(self, conversation_id: str, message: Message) -> bool:
        """Add message to conversation"""
        # Debug: Check what we're saving
        msg_dict = message.model_dump()
        # print(f"\n💾 STORAGE DEBUG:")
        # print(f"  Message role: {msg_dict['role']}")
        # print(f"  Has sources in dict: {'sources' in msg_dict}")
        # print(f"  Sources value: {msg_dict.get('sources')}")        
        result = await self.db.conversations.update_one(
            {"conversation_id": conversation_id},
            {
                "$push": {"messages": message.model_dump()},
                "$set": {"last_activity": datetime.utcnow()}
            }
        )
        return result.modified_count > 0
    
    async def get_user_conversations(
        self, 
        bot_id: str, 
        user_id: str,
        skip: int = 0,
        limit: int = 10
    ) -> List[Conversation]:
        """Get all conversations for a user with a specific bot"""
        cursor = self.db.conversations.find(
            {"bot_id": bot_id, "user_id": user_id}
        ).sort("last_activity", -1).skip(skip).limit(limit)
        
        conversations = []
        async for conv_dict in cursor:
            conv_dict.pop("_id", None)
            conversations.append(Conversation(**conv_dict))
        return conversations
    
    async def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation"""
        result = await self.db.conversations.delete_one({"conversation_id": conversation_id})
        return result.deleted_count > 0


# Global storage instance
storage = StorageService()