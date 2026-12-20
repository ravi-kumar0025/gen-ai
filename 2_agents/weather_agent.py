import json
import requests
import subprocess
from ollama import Client
from langsmith import traceable

client = Client(host="http://localhost:11434")
model = "qwen2.5:3b"

@traceable
def get_weather(city: str):
    geo = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1},
        timeout=10
    ).json()

    if not geo.get("results"):
        return {"error": "City not found"}

    loc = geo["results"][0]

    weather = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": loc["latitude"],
            "longitude": loc["longitude"],
            "current": "temperature_2m,relative_humidity_2m,wind_speed_10m"
        },
        timeout=10
    ).json()["current"]

    return {
        "city": loc["name"],
        "temperature": weather["temperature_2m"],
        "humidity": weather["relative_humidity_2m"],
        "wind_speed": weather["wind_speed_10m"]
    }

@traceable
def sum_numbers(numbers: list):
    return sum(numbers)

@traceable
def run_terminal(command: str):
    confirm = input(f"Execute '{command}'? (yes/no): ")

    if confirm.lower() != "yes":
        return "Command cancelled"

    result = subprocess.run(
        command,
        shell=True,
        capture_output=True,
        text=True,
        timeout=15
    )

    return result.stdout or result.stderr or "Command executed"

@traceable(name="ollama_llm_call")
def call_llm(messages):
    return client.chat(
        model=model,
        messages=messages,
        format="json",
        options={"temperature": 0}
    )
    
    
tools = {
    "get_weather": {
        "fn": get_weather,
        "description": "Get current weather of a city."
    },
    "sum": {
        "fn": sum_numbers,
        "description": "Add a list of numbers."
    },
    "run_terminal": {
        "fn": run_terminal,
        "description": "Execute terminal commands."
    }
}



system_prompt = """
You are an AI agent.

Available tools:
1. get_weather(city)
2. sum(numbers)
3. run_terminal(command)

Rules:
- Use tools whenever required.
- You can call multiple tools for one query.
- You can call the same tool multiple times.
- After each tool call, read its observation.
- Never invent tool results.
- Never suggest a command when the user asks you to execute it.
- Use run_terminal for file operations and terminal commands.
- Once the complete task is finished, return output.

For tool calls, return:
{
    "step": "action",
    "function": "tool_name",
    "arguments": {}
}

For final answers, return:
{
    "step": "output",
    "content": "Final answer"
}

Return only valid JSON.
"""

@traceable(name="run_agent")
def run_agent(query):

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query}
    ]
    for i in range(8):
        response = call_llm(messages)
        decision = json.loads(response["message"]["content"])

        if decision.get("step") == "action":
            name = decision["function"]
            args = decision["arguments"]

            if name not in tools:
                return f"Unknown tool: {name}"

            result = tools[name]["fn"](**args)
            messages.append({
                "role": "assistant",
                "content": json.dumps(decision)
            })
            messages.append({
                "role": "user",
                "content": f"Observation: {result}\nDecide the next step."
            })

        elif decision.get("step") == "output":
            return decision["content"]

        else:
            return f"Invalid response: {decision}"

    return "Maximum steps reached."

while True:
    query = input("\nYou: ")
    if query.lower() in ["exit", "quit", "bye"]:
        break
    result = run_agent(query)
    print("AI:", result)