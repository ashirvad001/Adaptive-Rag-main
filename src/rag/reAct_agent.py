"""
ReAct agent setup for document retrieval and question answering.

Agent creation is deferred to the first request so the server can start up
even when API keys are missing or invalid.
"""

import os

from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

from src.config.settings import Config
from src.llms.openai import llm
from src.rag.retriever_setup import get_retriever

config = Config()

# Lazily initialised — populated on first call to get_agent_executor()
_agent_executor = None


def get_agent_executor() -> AgentExecutor:
    """Return a cached AgentExecutor, building it on the first call."""
    global _agent_executor

    if _agent_executor is not None:
        return _agent_executor

    # Initialize tools
    tools = [get_retriever()]

    # Load document description if available
    if os.path.exists("description.txt"):
        with open("description.txt", "r", encoding="utf-8") as f:
            description = f.read()  # noqa: F841
    else:
        description = None  # noqa: F841

    # Create ReAct agent prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", config.prompt("system_prompt")),
        ("human", "{input}"),
        ("ai", "{agent_scratchpad}")
    ])

    # Build the ReAct agent and executor
    react_agent = create_react_agent(llm, tools, prompt)
    _agent_executor = AgentExecutor(
        agent=react_agent,
        tools=tools,
        handle_parsing_errors=True,
        max_iterations=2,
        verbose=True,
        return_intermediate_steps=True
    )

    return _agent_executor


# Keep a module-level alias so existing imports of `agent_executor` still work,
# but resolve lazily via the property-like call.
agent_executor = get_agent_executor
