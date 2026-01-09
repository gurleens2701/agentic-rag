#!/usr/bin/env python3
"""
Quick test script to verify your setup works.
Run this BEFORE launching the full UI.
"""

import os
from dotenv import load_dotenv

print("=" * 60)
print("🧪 AGENTIC RAG - SETUP VERIFICATION")
print("=" * 60)

# Step 1: Check .env file
print("\n1️⃣ Checking .env file...")
load_dotenv()

openai_key = os.getenv('OPENAI_API_KEY')
tavily_key = os.getenv('TAVILY_API_KEY')

if not openai_key or openai_key == 'your-openai-key-here':
    print("   ❌ OPENAI_API_KEY not set!")
    print("   📝 Edit .env file and add your OpenAI API key")
    exit(1)
else:
    print(f"   ✅ OPENAI_API_KEY found: {openai_key[:20]}...")

if tavily_key and tavily_key != 'your-tavily-key-here':
    print(f"   ✅ TAVILY_API_KEY found: {tavily_key[:15]}...")
else:
    print("   ⚠️  TAVILY_API_KEY not set (web search will be disabled)")

# Step 2: Check imports
print("\n2️⃣ Checking imports...")
try:
    from langchain.agents import initialize_agent, AgentType
    print("   ✅ langchain.agents")
    
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    print("   ✅ langchain_openai")
    
    from langchain_community.vectorstores import FAISS
    print("   ✅ FAISS vector store")
    
    from langchain_community.document_loaders import PyPDFLoader
    print("   ✅ PDF loader")
    
    import gradio
    print("   ✅ Gradio UI")
    
except ImportError as e:
    print(f"   ❌ Import error: {e}")
    print("   📝 Run: pip install -r requirements.txt")
    exit(1)

# Step 3: Test OpenAI connection
print("\n3️⃣ Testing OpenAI connection...")
try:
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    response = llm.invoke("Say 'Hello, setup complete!' in exactly those words.")
    print(f"   ✅ OpenAI responded: {response.content}")
except Exception as e:
    print(f"   ❌ OpenAI error: {e}")
    print("   📝 Check your API key is valid and has credits")
    exit(1)

# Step 4: Test embeddings
print("\n4️⃣ Testing embeddings...")
try:
    embeddings = OpenAIEmbeddings()
    test_embedding = embeddings.embed_query("test")
    print(f"   ✅ Embeddings working (dimension: {len(test_embedding)})")
except Exception as e:
    print(f"   ❌ Embeddings error: {e}")
    exit(1)

# All good!
print("\n" + "=" * 60)
print("🎉 ALL CHECKS PASSED!")
print("=" * 60)
print("\nYou're ready to run the system:")
print("  python agentic_rag.py  # Test the RAG system")
print("  python app.py          # Launch the UI")
print("=" * 60)