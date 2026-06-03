"""Smoke test — verifies every install + every API key + LangSmith tracing."""
import os
from dotenv import load_dotenv
load_dotenv()

# 1. Verify env vars
assert os.environ.get("ANTHROPIC_API_KEY"), "ANTHROPIC_API_KEY missing"
assert os.environ.get("LANGSMITH_API_KEY"), "LANGSMITH_API_KEY missing"
assert os.environ.get("LANGSMITH_TRACING") == "true", "LANGSMITH_TRACING not set"
print("ok — env vars present")

# 2. Verify LangChain core imports
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
print("ok — langchain_core imports")

# 3. Verify Anthropic provider
from langchain_anthropic import ChatAnthropic
llm = ChatAnthropic(model="claude-sonnet-4-5-20250929", temperature=0)
print("ok — ChatAnthropic instantiated")

# 4. Run a one-shot through LangSmith (this trace appears in your project)
prompt = ChatPromptTemplate.from_template("Reply with exactly one word: 'pong'")
chain = prompt | llm | StrOutputParser()
result = chain.invoke({})
print(f"ok — chain ran: {result!r}")
assert "pong" in result.lower(), f"Unexpected response: {result}"

# 5. Verify LangGraph imports
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
print("ok — langgraph imports")

# 6. Verify LangSmith client
from langsmith import Client
client = Client()
projects = list(client.list_projects(limit=5))
print(f"ok — langsmith client connected ({len(projects)} projects visible)")

print("\nALL SMOKE TESTS PASSED. Proceed to 01-langchain-lcel-fundamentals.md")
