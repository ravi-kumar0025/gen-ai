from langchain.messages import HumanMessage
from graph import graph
from interrupt_handler import handle_interrupt
from langsmith import traceable
from dotenv import load_dotenv

load_dotenv()

@traceable
def main():
    user_id = input("Enter user ID: ")
    config = {
        "configurable": {
            "thread_id": user_id,
            "user_id":user_id
        }
    }

    while True:
        query = input("\nYou: ")
        result = graph.invoke(
            {
                "messages": [HumanMessage(content=query)],
                "assistant": ""
            },
            config=config
        )

        if "__interrupt__" in result:
            result = handle_interrupt(graph, result, config)

        print("Assistant:", result["assistant"])

main()