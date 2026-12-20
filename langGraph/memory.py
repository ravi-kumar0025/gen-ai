
from mem0 import Memory

user_id = "rk2"

config = {
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "collection_name": "langgraph_memories",
            "host": "localhost",
            "port": 6333,
            "embedding_model_dims": 4096
        }
    },
    "llm": {
        "provider": "ollama",
        "config": {
            "model": "qwen2.5:3b",
            "ollama_base_url": "http://localhost:11434",
            "temperature": 0
        }
    },
    "embedder": {
        "provider": "ollama",
        "config": {
            "model": "qwen3-embedding:latest",
            "ollama_base_url": "http://localhost:11434"
        }
    }
}

memory = Memory.from_config(config)


def add_memory(messages):
    return memory.add(
        messages,
        user_id=user_id
    )


def search_memory(query):
    return memory.search(
        query,
        filters={"user_id": user_id}
    )


def get_all_memories():
    return memory.get_all(
        user_id=user_id
    )


# if __name__ == "__main__":

#     messages = [
#         {
#             "role": "user",
#             "content": "My name is Ravi Kumar and I am learning LangGraph."
#         }
#     ]

#     print("\nAdding memory...")
#     print(add_memory(messages))

#     print("\nSearching memory...")
#     print(search_memory("What is my name?"))

#     print("\nAll memories...")
#     print(get_all_memories())
