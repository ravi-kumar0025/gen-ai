import os
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict, Literal, Annotated
import operator
from langchain.messages import AnyMessage
from llm import call_llm
from tools import tools
from langgraph.prebuilt import ToolNode
from pymongo import MongoClient
from langgraph.checkpoint.mongodb import MongoDBSaver
from memory import add_memory,search_memory
from langchain.messages import HumanMessage,AIMessage

class State(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    assistant: str
    memories: list

# llm node is here bro
def llm_node(state: State):
    return call_llm(
        state=state,
        memories=state.get("memories", [])
    )

# tool node is here bro
tool_node = ToolNode(tools)

# ye just to decide the path 
def should_continue(state: State) -> Literal["tools", "end"]:
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"

    return "end"


def search_memory_node(state: State, config):
    user_id = config["configurable"]["user_id"]

    query = next(
        msg.content for msg in reversed(state["messages"])
        if isinstance(msg, HumanMessage)
    )

    memories = search_memory(query, user_id)
    return {"memories": memories}


def add_memory_node(state: State, config):
    user_id = config["configurable"]["user_id"]
    human_message = next(
        msg for msg in reversed(state["messages"])
        if isinstance(msg, HumanMessage)
    )

    assistant_message = next(
        msg for msg in reversed(state["messages"])
        if isinstance(msg, AIMessage) and msg.content
    )

    messages = [
        {"role": "user", "content": human_message.content},
        {"role": "assistant", "content": assistant_message.content}
    ]

    add_memory(messages, user_id)

    return {}

client = MongoClient(os.getenv("MONGODB_URI"))
client.admin.command("ping")

checkpointer = MongoDBSaver(
    client,
    db_name="telephony_assistant"
)

builder = StateGraph(State)

# chalo add nodes
builder.add_node("search_memory", search_memory_node)
builder.add_node("llm", llm_node)
builder.add_node("tools", tool_node)
builder.add_node("add_memory", add_memory_node)

# edges now
builder.add_edge(START, "search_memory")
builder.add_edge("search_memory", "llm")

builder.add_conditional_edges(
    "llm",
    should_continue,
    {
        "tools": "tools",
        "end": "add_memory"
    }
)

builder.add_edge("tools", "llm")
builder.add_edge("add_memory", END)

graph=builder.compile(checkpointer=checkpointer)
