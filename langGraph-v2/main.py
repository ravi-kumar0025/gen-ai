
import os
from dotenv import load_dotenv

from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.types import Command

from interrupts import create_graph

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")

thread_id = "user-1"

config = {
    "configurable": {
        "thread_id": thread_id
    }
}

with MongoDBSaver.from_conn_string(MONGODB_URI,"langgraph-v2") as checkpointer:

    graph = create_graph(checkpointer)
    print("\n--- LangGraph Human Interrupt ---")
    
    result = graph.invoke(
        {"name": "", "message": ""},
        config
    )

    if "__interrupt__" in result:
        question = result["__interrupt__"][0].value

        print(f"\nAI: {question}")
        answer = input("You: ")

        result = graph.invoke(
            Command(resume=answer),
            config
        )

    print(f"\nAI: {result['message']}")
    print("\nGraph completed successfully.")
