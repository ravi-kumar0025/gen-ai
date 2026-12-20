
from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain.messages import AnyMessage, SystemMessage, ToolMessage
from typing_extensions import TypedDict, Annotated
from typing import Literal
import operator

from langgraph.graph import StateGraph, START, END

from memory import search_memory, add_memory, user_id

model = init_chat_model(
    "qwen2.5:3b",
    model_provider="ollama",
    temperature=0
)

# -------------------- Tools --------------------

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@tool
def divide(a: int, b: int) -> float:
    """Divide the first integer by the second integer."""
    if b == 0:
        raise ValueError("Cannot divide by zero.")
    return a / b


tools = [add, multiply, divide]
tools_by_name = {t.name: t for t in tools}

model_with_tools = model.bind_tools(tools)


# -------------------- State --------------------

class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    memories: str
    add: int
    multiply: int
    divide: int
    user_input: str
    ai_response: str
    llm_calls: int


# -------------------- Retrieve Memory --------------------

def retrieve_memory(state: MessagesState):

    try:
        result = search_memory(state["user_input"])

        memory_list = result.get("results", [])

        memories = "\n".join(
            item["memory"] for item in memory_list
        )

        print("\nRetrieved memories:", memories)

    except Exception as e:
        print("Memory retrieval error:", e)
        memories = ""

    return {"memories": memories}


# -------------------- LLM Call --------------------

def llm_call(state: MessagesState):

    response = model_with_tools.invoke(
        [
            SystemMessage(
                content=f"""
                You are a helpful arithmetic assistant.

                User memories:
                {state["memories"]}

                Instructions:
                1. Use retrieved memories when relevant.
                2. Treat memories as information about the user.
                3. Never invent personal information.
                4. Use tools for arithmetic calculations.
                5. Only pass actual integer values as arguments.
                6. Wait for tool results before using them.
                7. Give the final answer using actual tool results.
                8. If query is not related to tools usage then simply answer it based on ur knowledge.
                """
            )
        ] + state["messages"]
    )

    response_content = response.content
    return {
        "messages": [response],
        "ai_response": response_content or "",
        "llm_calls": state.get("llm_calls", 0) + 1
    }


# -------------------- Tool Node --------------------

def tool_node(state: MessagesState):

    result = []

    updates = {
        "add": state["add"],
        "multiply": state["multiply"],
        "divide": state["divide"]
    }

    for tool_call in state["messages"][-1].tool_calls:

        tool_name = tool_call["name"]
        selected_tool = tools_by_name[tool_name]

        try:
            observation = selected_tool.invoke(tool_call["args"])
        except Exception as e:
            observation = f"Tool error: {e}"

        updates[tool_name] += 1

        result.append(
            ToolMessage(
                content=str(observation),
                tool_call_id=tool_call["id"]
            )
        )

    return {
        "messages": result,
        **updates
    }


# -------------------- Save Memory --------------------

def save_memory(state: MessagesState):

    interaction = [
        {
            "role": "user",
            "content": state["user_input"]
        },
        {
            "role": "assistant",
            "content": state["ai_response"]
        }
    ]

    try:
        result = add_memory(interaction)
        print("\nMemory saved:", result)

    except Exception as e:
        print("Memory saving error:", e)

    return {}


# -------------------- Routing --------------------

def should_continue(
    state: MessagesState
) -> Literal["tool_node", "save_memory"]:

    if state["messages"][-1].tool_calls:
        return "tool_node"

    return "save_memory"


# -------------------- Build Graph --------------------

agent_builder = StateGraph(MessagesState)

agent_builder.add_node("retrieve_memory", retrieve_memory)
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tool_node", tool_node)
agent_builder.add_node("save_memory", save_memory)

agent_builder.add_edge(START, "retrieve_memory")
agent_builder.add_edge("retrieve_memory", "llm_call")

agent_builder.add_conditional_edges(
    "llm_call",
    should_continue,
    ["tool_node", "save_memory"]
)

agent_builder.add_edge("tool_node", "llm_call")
agent_builder.add_edge("save_memory", END)

agent = agent_builder.compile()
