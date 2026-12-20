# from ollama import Client

# client = Client(host="http://localhost:11434")

# response = client.chat(
#     model="qwen2.5:3b",
#     messages=[
#         {"role": "user", "content": "Hello"}
#     ]
# )

# print(response["message"]["content"])

from fastapi import FastAPI, Body
from ollama import Client

app = FastAPI()

client = Client(
    host="http://localhost:11434"
)

client.pull("qwen2.5:3b")

@app.post("/chat")
def chat(message: str = Body(..., description="Chat message")):
    response = client.chat(
        model="qwen2.5:3b",
        messages=[
            {"role": "user", "content": message}
        ]
    )

    return response["message"]["content"]
