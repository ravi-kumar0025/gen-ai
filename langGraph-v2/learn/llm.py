
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage
from tools import tools

from memory import add_memory, search_memory
model = init_chat_model(
    "qwen2.5:3b",
    model_provider="ollama",
    temperature=0
)

model_with_tools = model.bind_tools(tools)

system_prompt = """
    You are an AI customer support assistant for a telephony company.

    You have access to a tool called human_assistant.

    Your responsibilities:
    - Handle greetings yourself.
    - Answer general questions yourself.
    - Help customers with their queries.
    - Ask clarifying questions when necessary.

    Tool usage:
    - Use human_assistant only when the customer explicitly wants
    to communicate with a human representative.
    - Do not use it simply because the customer is new.
    - Do not use it because the customer asks for help.
    - Do not use it for greetings.
    - Never assume the customer wants human assistance.
"""

def call_llm(state: dict,memories:None):
    """LLM decides whether to call a tool or answer."""
    memory_context = str(memories) if memories else "No relevant memories found."

    response = model_with_tools.invoke(
        [
            SystemMessage(content=system_prompt)
        ] + state["messages"]
    )

    return {
        "messages": [response],
        "assistant": response.content or ""
    }
