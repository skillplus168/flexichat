"""
Quick test script to verify chatbot service is working.
Run this after starting the service to test basic functionality.

Usage: python test_chatbot.py
"""

import httpx
import asyncio
import json


BASE_URL = "http://localhost:8001"


async def test_health():
    """Test health endpoint"""
    async with httpx.AsyncClient() as client:
        response = await client.get(f"{BASE_URL}/health")
        print("✅ Health Check:", response.json())
        return response.status_code == 200


async def create_test_bot():
    """Create a test instructor bot"""
    bot_config = {
        "bot_name": "Test Python Instructor",
        "bot_type": "instructor",
        "description": "Test bot for Python teaching",
        "provider": "anthropic",  # Change to "openai" if you prefer
        "model_name": "claude-sonnet-4-20250514",  # or "gpt-4"
        "temperature": 0.7,
        "max_tokens": 1500,
        "system_prompt": "You are a helpful Python programming instructor. Explain concepts clearly with examples.",
        "greeting_message": "Hi! I'm your Python instructor. What would you like to learn?",
        "max_history_length": 10,
        "memory_window": 5
    }
    
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{BASE_URL}/api/v1/bots",
            json=bot_config,
            timeout=30.0
        )
        
        if response.status_code == 201:
            bot = response.json()
            print(f"✅ Bot Created: {bot['bot_id']} - {bot['bot_name']}")
            return bot['bot_id']
        else:
            print(f"❌ Failed to create bot: {response.text}")
            return None


async def test_chat(bot_id: str):
    """Test chatting with bot"""
    messages = [
        "What is a Python list?",
        "Can you show me an example?",
        "How do I add items to a list?"
    ]
    
    conversation_id = None
    
    for message in messages:
        chat_request = {
            "message": message,
            "user_id": "test_user_123",
            "conversation_id": conversation_id
        }
        
        async with httpx.AsyncClient() as client:
            print(f"\n💬 User: {message}")
            
            response = await client.post(
                f"{BASE_URL}/api/v1/chat/{bot_id}",
                json=chat_request,
                timeout=60.0
            )
            
            if response.status_code == 200:
                result = response.json()
                conversation_id = result['conversation_id']
                print(f"🤖 Bot: {result['bot_response'][:200]}...")
                print(f"   (Conversation ID: {conversation_id})")
            else:
                print(f"❌ Chat failed: {response.text}")
                return None
    
    return conversation_id


async def test_get_history(bot_id: str, conversation_id: str):
    """Test getting conversation history"""
    async with httpx.AsyncClient() as client:
        response = await client.get(
            f"{BASE_URL}/api/v1/chat/{bot_id}/conversations/test_user_123?conversation_id={conversation_id}"
        )
        
        if response.status_code == 200:
            history = response.json()
            print(f"\n📜 Conversation History:")
            print(f"   Messages: {history['message_count']}")
            print(f"   Started: {history['started_at']}")
            return True
        else:
            print(f"❌ Failed to get history: {response.text}")
            return False


async def cleanup_bot(bot_id: str):
    """Delete test bot"""
    async with httpx.AsyncClient() as client:
        response = await client.delete(f"{BASE_URL}/api/v1/bots/{bot_id}")
        if response.status_code == 204:
            print(f"\n🗑️  Bot deleted: {bot_id}")
        else:
            print(f"⚠️  Failed to delete bot: {response.text}")


async def main():
    """Run all tests"""
    print("=" * 60)
    print("🧪 Testing Chatbot Service")
    print("=" * 60)
    
    try:
        # Test 1: Health check
        print("\n1️⃣  Testing Health Endpoint...")
        if not await test_health():
            print("❌ Service is not running. Start it first!")
            return
        
        # Test 2: Create bot
        print("\n2️⃣  Creating Test Bot...")
        bot_id = await create_test_bot()
        if not bot_id:
            print("❌ Failed to create bot. Check API keys in .env!")
            return
        
        # Test 3: Chat
        print("\n3️⃣  Testing Chat Functionality...")
        conversation_id = await test_chat(bot_id)
        if not conversation_id:
            return
        
        # Test 4: Get history
        print("\n4️⃣  Testing Conversation History...")
        await test_get_history(bot_id, conversation_id)
        
        # Cleanup
        print("\n5️⃣  Cleanup...")
        await cleanup_bot(bot_id)
        
        print("\n" + "=" * 60)
        print("✅ All tests passed!")
        print("=" * 60)
        
    except httpx.ConnectError:
        print("\n❌ Cannot connect to service. Is it running on http://localhost:8001?")
        print("   Start it with: python app/main.py")
    except Exception as e:
        print(f"\n❌ Test failed with error: {str(e)}")


if __name__ == "__main__":
    asyncio.run(main())