# app/core/llm_service.py

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from typing import List, Dict

from app.models.domain import ModelConfig, ModelProvider
from app.config import settings


class LLMService:
    """
    Model-agnostic LLM service using LangChain.
    Provides unified interface to different LLM providers.
    """
    
    def __init__(self):
        self.providers = {}
    
    def _get_chat_model(self, config: ModelConfig):
        """Get LangChain chat model based on configuration"""
        
        if config.provider == ModelProvider.OPENAI:
            if not settings.openai_api_key:
                raise ValueError("OpenAI API key not configured")
            
            return ChatOpenAI(
                model=config.model_name,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                top_p=config.top_p,
                api_key=settings.openai_api_key
            )
        
        elif config.provider == ModelProvider.ANTHROPIC:
            if not settings.anthropic_api_key:
                raise ValueError("Anthropic API key not configured")
            
            return ChatAnthropic(
                model=config.model_name,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                top_p=config.top_p,
                api_key=settings.anthropic_api_key
            )
        
        elif config.provider == ModelProvider.GOOGLE:
            if not settings.google_api_key:
                raise ValueError("Google API key not configured")
            
            return ChatGoogleGenerativeAI(
                model=config.model_name,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                top_p=config.top_p,
                google_api_key=settings.google_api_key
            )
        
        else:
            raise ValueError(f"Unsupported provider: {config.provider}")
    
    def _format_messages(
        self, 
        system_prompt: str, 
        conversation_history: List[Dict[str, str]]
    ) -> List:
        """Format messages for LangChain"""
        messages = [SystemMessage(content=system_prompt)]
        
        for msg in conversation_history:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                messages.append(AIMessage(content=msg["content"]))
        
        return messages
    
    async def generate(
        self, 
        config: ModelConfig,
        system_prompt: str,
        conversation_history: List[Dict[str, str]],
        user_message: str
    ) -> str:
        """
        Generate response from LLM
        
        Args:
            config: Model configuration
            system_prompt: System prompt defining bot behavior
            conversation_history: List of previous messages
            user_message: Current user message
        
        Returns:
            Assistant's response
        """
        try:
            # Get chat model
            chat_model = self._get_chat_model(config)
            
            # Format messages
            messages = self._format_messages(system_prompt, conversation_history)
            messages.append(HumanMessage(content=user_message))
            
            # Generate response
            response = await chat_model.ainvoke(messages)
            
            return response.content
        
        except Exception as e:
            raise Exception(f"LLM generation failed: {str(e)}")
    
    async def generate_with_retry(
        self,
        config: ModelConfig,
        system_prompt: str,
        conversation_history: List[Dict[str, str]],
        user_message: str,
        max_retries: int = 3
    ) -> str:
        """Generate with automatic retry on failure"""
        last_error = None
        
        for attempt in range(max_retries):
            try:
                return await self.generate(
                    config, 
                    system_prompt, 
                    conversation_history, 
                    user_message
                )
            except Exception as e:
                last_error = e
                if attempt < max_retries - 1:
                    # Wait before retry (exponential backoff)
                    import asyncio
                    await asyncio.sleep(2 ** attempt)
                continue
        
        raise Exception(f"LLM generation failed after {max_retries} attempts: {str(last_error)}")


# Global LLM service instance
llm_service = LLMService()