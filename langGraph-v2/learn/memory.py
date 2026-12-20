
from mem0 import Memory

config = {
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "collection_name": "checkpoints+mem0",
            "host": "localhost",
            "port": 6333,
            "embedding_model_dims": 4096
        }
    },
    "llm": {
        "provider": "ollama",
        "config": {
            "model": "qwen2.5:3b",
            "temperature": 0,
            "ollama_base_url": "http://localhost:11434"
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

mem0 = Memory.from_config(config)


def add_memory(messages, user_id):
    return mem0.add(messages, user_id=user_id)


def search_memory(query, user_id):
    return mem0.search(
        query,
        filters={"user_id": user_id},
        top_k=5
    )


def get_all_memories(user_id):
    return mem0.get_all(
        filters={"user_id": user_id}
    )
