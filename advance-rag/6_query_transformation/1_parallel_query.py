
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

relevant_chunks = {}

for doc in retriever.similarity_search(query=query):
    relevant_chunks[doc.page_content] = doc

# Three generated queries
for i in range(3):
    for doc in retriever.similarity_search(query=queries[i]):
        relevant_chunks[doc.page_content] = doc

relevant_chunks = list(relevant_chunks.values())


SYSTEM_PROMPT = f"""
You are an AI assistant. Answer the user's query using the provided context.

Context:
{relevant_chunks}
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

