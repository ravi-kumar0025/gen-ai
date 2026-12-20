from langchain.tools import tool
from langgraph.types import interrupt

@tool
def human_assistant(reason: str) -> str:
    """Transfer the customer to a human assistant."""

    human_response = interrupt({
        "message": "Human assistance required",
        "reason": reason
    })

    return f"Human assistant response: {human_response}"

tools = [human_assistant]