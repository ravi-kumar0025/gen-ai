
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from ollama import chat
from ollama import ChatResponse

file_path = "./adobePs.pdf"

# loading
loader = PyPDFLoader(
    file_path=file_path
)
docs = loader.load()

# chunking
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=250
)
split_docs = text_splitter.split_documents(docs)


# embeddings
embedder = OllamaEmbeddings(
    model="qwen3-embedding:latest",
)

# ingestion
# vector_store = QdrantVectorStore.from_documents(
#     url="http://localhost:6333",
#     documents=split_docs,
#     collection_name="parallel_query",
#     embedding=embedder,
# )

# print("=======injection done========")

retriever = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    embedding=embedder,
    collection_name="parallel_query"
)

print("=============access done=============")

query = input("User: ")

response: ChatResponse = chat(
    model="qwen2.5:3b",
    messages=[
        {
            "role": "system",
            "content": "you are an ai assistant to help the user to get the correct answer by updating the user query. your task is to generate 3 more queries using the user query to cover the enough context for the user query."
        },
        {
            "role": "user",
            "content": query,
        },
    ],
)

queries = response.message.content.splitlines()
# print(queries)
print(f"info: queries generated")

# now got the 3 more queries, ab mere pass h 4 queries then go the retrieval

relevant_chunks = [ ]

relevant_chunks.append(
    retriever.similarity_search(
        query=query
    )
)

for i in range(3):
    relevant_chunks.append(
        retriever.similarity_search(
            query=queries[i]
        )
    )


def reciprocal_rank_fusion(results, k=60):
    scores = {}
    print(f"reciprocal rank fusion in progress.........")
    for docs in results:
        for rank, doc in enumerate(docs):
            doc_id = doc.metadata["source"]

            if doc_id not in scores:
                scores[doc_id] = {
                    "score": 0,
                    "doc": doc
                }

            scores[doc_id]["score"] += 1 / (k + rank + 1)

    ranked_docs = sorted(
        scores.values(),
        key=lambda x: x["score"],
        reverse=True
    )

    return [item["doc"] for item in ranked_docs]

relevant_chunks = reciprocal_rank_fusion(relevant_chunks)


SYSTEM_PROMPT = f"""
You are an AI assistant. Answer the user's query using the provided context.

Context: {relevant_chunks}
"""

response: ChatResponse = chat(
    model='qwen2.5:3b',
    messages=[
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': query},
    ],
)

print(f"Agent: {response.message.content}")

# what is the most interesting part of the problem statement

