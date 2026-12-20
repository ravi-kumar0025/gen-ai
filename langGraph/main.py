from dotenv import load_dotenv
from langchain.messages import HumanMessage
from graph import agent

load_dotenv()

while True:
    query = input("You: ")

    initial_state = {
        "messages": [HumanMessage(content=query)],
        "add": 0,
        "multiply": 0,
        "divide": 0,
        "user_input": query,
        "ai_response": "",
        "llm_calls": 0
    }

    response = agent.invoke(
        initial_state
    )

    print("\nAI:", response["ai_response"])

    # print("\nFinal State:")
    # for key, value in response.items():
    #     print(f"{key}: {value}")
