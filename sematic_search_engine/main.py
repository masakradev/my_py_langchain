import getpass
import os

import asyncio
from dotenv import load_dotenv

load_dotenv()


from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

# os.environ["LANGSMITH_TRACING"] = "true"
# os.environ["LANGSMITH_API_KEY"] = ""


from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings



from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


# documents = [
#     Document(
#         page_content="Dogs are great companions, known for their loyalty and friendliness.",
#         metadata={"source": "mammal-pets-doc"},
#     ),
#     Document(
#         page_content="Cats are independent pets that often enjoy their own space.",
#         metadata={"source": "mammal-pets-doc"},
#     ),
# ]

from langchain_postgres import PGEngine, PGVectorStore

pg_engine = PGEngine.from_connection_string(
    url="postgresql+psycopg://postgres:password@127.0.0.1:5432/example_db"
)

file_path = "nke-10k-2023.pdf"
loader = PyPDFLoader(file_path)

docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=200, add_start_index=True
)
all_splits = text_splitter.split_documents(docs)

# print(f"{docs[0].page_content[:200]}\n")
# print(docs[0].metadata)

# print(len(docs))

make_vectors = False
#embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", chunk_size=100)

embeddings = OpenAIEmbeddings(model="text-embedding-3-small", chunk_size=100)


vector_store = PGVectorStore.create_sync(
    engine=pg_engine,
    table_name='test_table',
    embedding_service=embeddings
)

# ids = vector_store.add_documents(documents=all_splits)


#vector_store = InMemoryVectorStore(embeddings)




results = vector_store.similarity_search(
    "How many distribution centers does Nike have in the US?"
)

# print(results)
print(results[0])

