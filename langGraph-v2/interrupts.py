
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt


class State(TypedDict):
    name: str
    message: str


def ask_human(state: State):
    answer = interrupt("What is your name?")
    return {"name": answer}


def final_step(state: State):
    return {"message": f"Hello, {state['name']}!"}


def create_graph(checkpointer):
    builder = StateGraph(State)

    builder.add_node("ask_human", ask_human)
    builder.add_node("final_step", final_step)

    builder.add_edge(START, "ask_human")
    builder.add_edge("ask_human", "final_step")
    builder.add_edge("final_step", END)

    return builder.compile(checkpointer=checkpointer)
