# app/services/analytics.py

"""
Analytics service for bot usage and knowledge effectiveness.
"""

from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
from collections import Counter
from app.services.storage import storage


class AnalyticsService:
    """
    Analyze bot usage, popular questions, and knowledge effectiveness.
    """
    
    async def get_bot_stats(self, bot_id: str) -> Dict[str, Any]:
        """
        Get overall statistics for a bot.
        
        Args:
            bot_id: Bot identifier
        
        Returns:
            Statistics dictionary
        """
        bot = await storage.get_bot(bot_id)
        if not bot:
            raise ValueError(f"Bot not found: {bot_id}")
        
        # Get all conversations for this bot
        conversations = await storage.db.conversations.find(
            {"bot_id": bot_id}
        ).to_list(length=None)
        
        total_conversations = len(conversations)
        total_messages = sum(len(conv.get("messages", [])) for conv in conversations)
        
        # Count user messages only
        user_messages = 0
        for conv in conversations:
            user_messages += sum(1 for msg in conv.get("messages", []) if msg.get("role") == "user")
        
        # Get active users
        unique_users = set(conv.get("user_id") for conv in conversations)
        
        return {
            "bot_id": bot_id,
            "bot_name": bot.bot_name,
            "total_conversations": total_conversations,
            "total_messages": total_messages,
            "total_user_questions": user_messages,
            "unique_users": len(unique_users),
            "avg_messages_per_conversation": round(total_messages / total_conversations, 2) if total_conversations > 0 else 0,
            "rag_enabled": bot.rag_config and bot.rag_config.enabled,
            "knowledge_sources": len(bot.knowledge_sources) if bot.knowledge_sources else 0
        }
    
    async def get_popular_questions(
        self, 
        bot_id: str, 
        limit: int = 10,
        days: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Get most frequently asked questions.
        
        Args:
            bot_id: Bot identifier
            limit: Number of questions to return
            days: Only include questions from last N days (optional)
        
        Returns:
            List of popular questions with count
        """
        query = {"bot_id": bot_id}
        
        if days:
            cutoff_date = datetime.utcnow() - timedelta(days=days)
            query["last_activity"] = {"$gte": cutoff_date}
        
        conversations = await storage.db.conversations.find(query).to_list(length=None)
        
        # Extract all user questions
        questions = []
        for conv in conversations:
            for msg in conv.get("messages", []):
                if msg.get("role") == "user":
                    questions.append(msg.get("content", "").strip().lower())
        
        # Count frequencies
        question_counts = Counter(questions)
        
        # Get top questions
        popular = [
            {"question": q, "count": count}
            for q, count in question_counts.most_common(limit)
        ]
        
        return popular
    
    async def get_source_usage(self, bot_id: str) -> List[Dict[str, Any]]:
        """
        Analyze which knowledge sources are used most.
        
        Args:
            bot_id: Bot identifier
        
        Returns:
            List of sources with usage statistics
        """
        conversations = await storage.db.conversations.find(
            {"bot_id": bot_id}
        ).to_list(length=None)
        
        source_usage = {}
        
        for conv in conversations:
            for msg in conv.get("messages", []):
                if msg.get("role") == "assistant" and msg.get("sources"):
                    for source in msg["sources"]:
                        source_name = source.get("source_name", "Unknown")
                        
                        if source_name not in source_usage:
                            source_usage[source_name] = {
                                "source_name": source_name,
                                "times_used": 0,
                                "avg_similarity_score": 0,
                                "scores": []
                            }
                        
                        source_usage[source_name]["times_used"] += 1
                        score = source.get("similarity_score", 0)
                        source_usage[source_name]["scores"].append(score)
        
        # Calculate averages
        result = []
        for source_name, data in source_usage.items():
            if data["scores"]:
                data["avg_similarity_score"] = round(
                    sum(data["scores"]) / len(data["scores"]), 3
                )
            del data["scores"]
            result.append(data)
        
        # Sort by usage
        result.sort(key=lambda x: x["times_used"], reverse=True)
        
        return result
    
    async def get_knowledge_gaps(
        self, 
        bot_id: str,
        threshold: float = 0.6
    ) -> List[Dict[str, Any]]:
        """
        Identify questions where RAG didn't find good answers (low similarity scores).
        These indicate knowledge gaps.
        
        Args:
            bot_id: Bot identifier
            threshold: Similarity threshold (questions below this are gaps)
        
        Returns:
            List of questions with low-quality matches
        """
        conversations = await storage.db.conversations.find(
            {"bot_id": bot_id}
        ).to_list(length=None)
        
        gaps = []
        
        for conv in conversations:
            messages = conv.get("messages", [])
            
            for i, msg in enumerate(messages):
                if msg.get("role") == "assistant":
                    sources = msg.get("sources", [])
                    
                    # Get corresponding user question
                    user_question = None
                    if i > 0 and messages[i-1].get("role") == "user":
                        user_question = messages[i-1].get("content")
                    
                    if sources and user_question:
                        # Check if all sources have low scores
                        max_score = max(s.get("similarity_score", 0) for s in sources)
                        
                        if max_score < threshold:
                            gaps.append({
                                "question": user_question,
                                "max_similarity_score": round(max_score, 3),
                                "timestamp": msg.get("timestamp")
                            })
                    elif not sources and user_question:
                        # No sources found at all
                        gaps.append({
                            "question": user_question,
                            "max_similarity_score": 0,
                            "timestamp": msg.get("timestamp")
                        })
        
        # Remove duplicates and sort by score
        unique_gaps = {gap["question"]: gap for gap in gaps}
        result = list(unique_gaps.values())
        result.sort(key=lambda x: x["max_similarity_score"])
        
        return result
    
    async def get_user_activity(
        self, 
        bot_id: str, 
        user_id: str
    ) -> Dict[str, Any]:
        """
        Get activity statistics for a specific user.
        
        Args:
            bot_id: Bot identifier
            user_id: User identifier
        
        Returns:
            User activity statistics
        """
        conversations = await storage.db.conversations.find({
            "bot_id": bot_id,
            "user_id": user_id
        }).to_list(length=None)
        
        if not conversations:
            return {
                "user_id": user_id,
                "total_conversations": 0,
                "total_questions": 0,
                "first_interaction": None,
                "last_interaction": None
            }
        
        total_questions = sum(
            sum(1 for msg in conv.get("messages", []) if msg.get("role") == "user")
            for conv in conversations
        )
        
        # Get first and last interaction times
        all_timestamps = []
        for conv in conversations:
            if conv.get("started_at"):
                all_timestamps.append(conv["started_at"])
            if conv.get("last_activity"):
                all_timestamps.append(conv["last_activity"])
        
        return {
            "user_id": user_id,
            "total_conversations": len(conversations),
            "total_questions": total_questions,
            "first_interaction": min(all_timestamps) if all_timestamps else None,
            "last_interaction": max(all_timestamps) if all_timestamps else None,
            "avg_questions_per_conversation": round(total_questions / len(conversations), 2) if conversations else 0
        }
    
    async def get_time_series_usage(
        self, 
        bot_id: str,
        days: int = 7
    ) -> List[Dict[str, Any]]:
        """
        Get usage over time (daily breakdown).
        
        Args:
            bot_id: Bot identifier
            days: Number of days to include
        
        Returns:
            Daily usage statistics
        """
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        
        conversations = await storage.db.conversations.find({
            "bot_id": bot_id,
            "started_at": {"$gte": cutoff_date}
        }).to_list(length=None)
        
        # Group by date
        daily_stats = {}
        
        for conv in conversations:
            date = conv.get("started_at").date() if conv.get("started_at") else None
            if not date:
                continue
            
            date_str = date.isoformat()
            
            if date_str not in daily_stats:
                daily_stats[date_str] = {
                    "date": date_str,
                    "conversations": 0,
                    "messages": 0,
                    "unique_users": set()
                }
            
            daily_stats[date_str]["conversations"] += 1
            daily_stats[date_str]["messages"] += len(conv.get("messages", []))
            daily_stats[date_str]["unique_users"].add(conv.get("user_id"))
        
        # Convert to list and format
        result = []
        for date_str, stats in sorted(daily_stats.items()):
            result.append({
                "date": date_str,
                "conversations": stats["conversations"],
                "messages": stats["messages"],
                "unique_users": len(stats["unique_users"])
            })
        
        return result


# Global analytics service instance
analytics_service = AnalyticsService()