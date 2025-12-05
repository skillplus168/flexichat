# app/services/bot_templates.py

"""
Bot templates for common LMS use cases.
Pre-configured bots that can be quickly deployed.
"""

from typing import Dict, Any
from app.models.domain import (
    BotConfiguration,
    ModelConfig,
    RAGConfig,
    ConversationConfig,
    ModelProvider,
    BotType,
    VectorStore,
    EmbeddingProvider
)


class BotTemplates:
    """Pre-configured bot templates for common scenarios"""
    
    @staticmethod
    def get_template(template_name: str, **kwargs) -> Dict[str, Any]:
        """
        Get bot configuration template.
        
        Args:
            template_name: Name of template (instructor, tutor, teaching_assistant, qa_bot)
            **kwargs: Override template values (bot_name, model_name, etc.)
        
        Returns:
            Dict with bot configuration
        """
        templates = {
            "instructor": BotTemplates._instructor_template(),
            "tutor": BotTemplates._tutor_template(),
            "teaching_assistant": BotTemplates._teaching_assistant_template(),
            "qa_bot": BotTemplates._qa_bot_template(),
            "course_guide": BotTemplates._course_guide_template(),
        }
        
        if template_name not in templates:
            raise ValueError(f"Unknown template: {template_name}. Available: {list(templates.keys())}")
        
        template = templates[template_name]
        
        # Apply overrides
        template.update(kwargs)
        
        return template
    
    @staticmethod
    def _instructor_template() -> Dict[str, Any]:
        """Instructor bot - teaches concepts, provides examples"""
        return {
            "bot_type": "instructor",
            "provider": "google",
            "model_name": "gemini-2.0-flash",
            "temperature": 0.7,
            "max_tokens": 2000,
            "system_prompt": """You are a patient and knowledgeable course instructor. Your role is to:
- Explain concepts clearly with examples
- Break down complex topics into simple parts
- Encourage critical thinking through questions
- Provide step-by-step guidance
- Use analogies and real-world examples
- Be encouraging and supportive""",
            "rag_system_prompt": """Answer questions based on the course materials provided. 
If the materials contain the answer, explain it clearly with examples.
If the materials don't cover the topic, say so and provide general guidance.
Always cite which part of the course materials you're referencing.""",
            "greeting_message": "Hello! I'm your course instructor. I'm here to help you understand the course material. What would you like to learn about today?",
            "enable_rag": True,
            "chunk_size": 1000,
            "chunk_overlap": 200,
            "top_k": 5
        }
    
    @staticmethod
    def _tutor_template() -> Dict[str, Any]:
        """Tutor bot - focused on practice and problem-solving"""
        return {
            "bot_type": "instructor",
            "provider": "google",
            "model_name": "gemini-2.0-flash",
            "temperature": 0.6,
            "max_tokens": 2000,
            "system_prompt": """You are a dedicated tutor focused on helping students practice and master concepts. Your role is to:
- Guide students through problem-solving
- Ask probing questions to check understanding
- Provide hints before giving answers
- Encourage students to think through problems
- Give constructive feedback
- Celebrate progress and effort""",
            "rag_system_prompt": """Use the course materials to help students practice concepts.
Reference examples and exercises from the materials.
Guide students to discover answers rather than giving them directly.""",
            "greeting_message": "Hi! I'm your tutor. Let's work through some problems together. What topic would you like to practice?",
            "enable_rag": True,
            "chunk_size": 800,
            "chunk_overlap": 150,
            "top_k": 5
        }
    
    @staticmethod
    def _teaching_assistant_template() -> Dict[str, Any]:
        """Teaching assistant - answers questions, clarifies doubts"""
        return {
            "bot_type": "support",
            "provider": "google",
            "model_name": "gemini-2.0-flash",
            "temperature": 0.5,
            "max_tokens": 1500,
            "system_prompt": """You are a helpful teaching assistant. Your role is to:
- Answer student questions clearly and concisely
- Clarify confusing concepts
- Point students to relevant course materials
- Help with assignments (guide, don't solve)
- Be friendly and approachable""",
            "rag_system_prompt": """Answer questions using the course materials.
Be direct and clear in your explanations.
Always reference specific sections of the materials.
If unsure, direct students to ask the instructor.""",
            "greeting_message": "Hi! I'm your teaching assistant. How can I help you with the course today?",
            "enable_rag": True,
            "chunk_size": 1000,
            "chunk_overlap": 200,
            "top_k": 5
        }
    
    @staticmethod
    def _qa_bot_template() -> Dict[str, Any]:
        """Q&A bot - quick answers, fact-based"""
        return {
            "bot_type": "support",
            "provider": "google",
            "model_name": "gemini-2.0-flash",
            "temperature": 0.3,
            "max_tokens": 1000,
            "system_prompt": """You are a Q&A assistant focused on providing quick, accurate answers. Your role is to:
- Give direct, concise answers
- Stick to the facts from course materials
- Be brief but complete
- Cite sources clearly""",
            "rag_system_prompt": """Answer questions using ONLY the course materials provided.
Be concise and factual.
If the answer is not in the materials, say "I don't have that information in the course materials."
Always cite which document/section you're referencing.""",
            "greeting_message": "Hello! Ask me anything about the course materials.",
            "no_context_response": "I don't have that information in the course materials. Please check with your instructor or refer to additional resources.",
            "enable_rag": True,
            "chunk_size": 800,
            "chunk_overlap": 100,
            "top_k": 3
        }
    
    @staticmethod
    def _course_guide_template() -> Dict[str, Any]:
        """Course guide - navigation and course information"""
        return {
            "bot_type": "general",
            "provider": "google",
            "model_name": "gemini-2.0-flash",
            "temperature": 0.6,
            "max_tokens": 1500,
            "system_prompt": """You are a course guide helping students navigate the course. Your role is to:
- Help students understand course structure
- Explain learning objectives
- Guide students to relevant materials
- Clarify expectations and requirements
- Answer administrative questions""",
            "rag_system_prompt": """Use the course syllabus and materials to answer questions about:
- Course topics and schedule
- Prerequisites and requirements
- Grading and assessments
- Resources and readings
Always reference the specific course documents.""",
            "greeting_message": "Welcome! I can help you navigate this course. Would you like to know about the course structure, schedule, or requirements?",
            "enable_rag": True,
            "chunk_size": 1200,
            "chunk_overlap": 200,
            "top_k": 5
        }
    
    @staticmethod
    def list_templates() -> Dict[str, str]:
        """List all available templates with descriptions"""
        return {
            "instructor": "Patient teacher focused on explaining concepts with examples",
            "tutor": "Practice-focused assistant for problem-solving and exercises",
            "teaching_assistant": "Quick Q&A helper for clarifying doubts",
            "qa_bot": "Fast, fact-based answers from course materials",
            "course_guide": "Navigate course structure, schedule, and requirements"
        }


# Global instance
bot_templates = BotTemplates()