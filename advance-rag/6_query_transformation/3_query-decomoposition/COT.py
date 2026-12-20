
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from ollama import chat, ChatResponse
import json

#  LOAD PDF 

file_path = "./adobePs.pdf"

loader = PyPDFLoader(file_path=file_path)
docs = loader.load()

# CHUNKING

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=250
)

split_docs = text_splitter.split_documents(docs)

#  EMBEDDINGS

embedder = OllamaEmbeddings(
    model="qwen3-embedding:latest"
)

#  INGESTION 

# vector_store = QdrantVectorStore.from_documents(
#     url="http://localhost:6333",
#     documents=split_docs,
#     collection_name="parallel_query",
#     embedding=embedder,
# )

# print("======= ingestion done ========")

#  RETRIEVER 

retriever = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    embedding=embedder,
    collection_name="parallel_query"
)

print("============= access done =============")

query = input("User: ")

#  QUERY DECOMPOSITION 

SYSTEM_PROMPT = """
You are a smart AI assistant.

Break the user's query into 3 to 5 smaller questions.

Return ONLY a valid JSON array in this format:

[
    {"step": "think", "content": "first question"},
    {"step": "think", "content": "second question"},
    {"step": "think", "content": "third question"}
]

Do not return markdown or explanations outside JSON.
"""

response: ChatResponse = chat(
    model="qwen2.5:3b",
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ],
)

# Convert JSON string into Python list
steps = json.loads(response.message.content)

# print("Agent: these are the agent steps:", steps)

#  EXECUTE STEPS 

step_outputs = []

for step in steps:

    context = step_outputs[-1] if step_outputs else ""

    response: ChatResponse = chat(
        model="qwen2.5:3b",
        messages=[
            {
                "role": "system",
                "content": f"""You are a smart AI assistant.
                    Use the previous step's output as context if available.

                    Context: {context}"""
            },
            {
                "role": "user",
                "content": step["content"],
            },
        ],
    )

    step_outputs.append(response.message.content)

#  FINAL RESPONSE 

response: ChatResponse = chat(
    model="qwen2.5:3b",
    messages=[
        {
            "role": "system",
            "content": f"""You are a smart AI assistant.
                        Use these intermediate results to answer the original question.

            Context:
            {step_outputs}"""
        },
        {
            "role": "user",
            "content": query,
        },
    ],
)

result = response.message.content

print(f"Agent: {result}")


