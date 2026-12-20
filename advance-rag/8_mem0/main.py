import ollama
from mem0 import Memory

USER_ID = "rk1"
OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = "qwen2.5:3b"
EMBED_MODEL = "qwen3-embedding:latest"

client = ollama.Client(host=OLLAMA_URL)

dims = len(client.embed(model=EMBED_MODEL, input="test").embeddings[0])

config = {
    "version": "v1.1",
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "collection_name": "mem0_here",
            "host": "localhost",
            "port": 6333,
            "embedding_model_dims": dims
        }
    },
    "llm": {
        "provider": "ollama",
        "config": {
            "model": CHAT_MODEL,
            "temperature": 0,
            "ollama_base_url": OLLAMA_URL
        }
    },
    "embedder": {
        "provider": "ollama",
        "config": {
            "model": EMBED_MODEL,
            "ollama_base_url": OLLAMA_URL
        }
    }
}

memory = Memory.from_config(config)

def chatting(message):
    
    result = memory.search(
        message, 
        filters={"user_id": USER_ID}
    )
    # print("*"*10,result)
    
    memories = [m["memory"] for m in result.get("results", []) if m.get("memory")]
    # print("*"*20,memories)
    
    system = f"""You are a helpful personal AI assistant.
                    Do not invent user information.
                    If context is provided then use the context to answer the users query else deny that you can not provide answer to it.
                    Now, you have to talk on my behalf (pretend that you are ravi kumar) to queries asked by user if you know about the user query.
                    Do not use the works like "Based on the information provided" that shows that you are an ai bot.
                    
                    Context: {memories}
                    """

    response = client.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": message}
        ]   
    )

    answer = response.message.content

    # print("\nAssistant:", answer)

    # add_result = memory.add(
    #     [
    #         {"role": "user", "content": message},
    #         {"role": "assistant", "content": answer}
    #     ],
    #     user_id=USER_ID
    # )

    # print("\nMEM0 ADD RESULT:", add_result)

    return answer


if __name__ == "__main__":
    print("Personal AI Assistant (type 'bye' to exit)")
    while True:
        message = input("\nYou: ").strip()
        if message.lower() in ["bye", "exit", "quit"]:
            break
        print("\nAssistant:", chatting(message))
