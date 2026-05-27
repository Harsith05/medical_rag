from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain.embeddings import SentenceTransformerEmbeddings

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain.retrievers import BM25Retriever, EnsembleRetriever
import pickle

# Embedding model
embeddings = SentenceTransformerEmbeddings(
    model_name="NeuML/pubmedbert-base-embeddings"
)

# Load PDFs
loader = DirectoryLoader(
    "data/",
    glob="**/*.pdf",
    show_progress=True,
    loader_cls=PyPDFLoader
)

documents = loader.load()

# Split text
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

texts = text_splitter.split_documents(documents)

with open("chunks.pkl", "wb") as f:
    pickle.dump(texts, f)

# Connect Qdrant
client = QdrantClient(
    url = "http://localhost:6333"
)

# Create collection manually
client.recreate_collection(
    collection_name="vector_db",
    vectors_config=VectorParams(
        size=768,
        distance=Distance.COSINE
    )
)

# Prepare vectors
vectors = []
payloads = []

for i, doc in enumerate(texts):
    vector = embeddings.embed_query(doc.page_content)

    vectors.append({
        "id": i,
        "vector": vector,
        "payload": {
            "page_content": doc.page_content,
            "metadata": doc.metadata
        }
    })


# Upload vectors
client.upsert(
    collection_name="vector_db",
    points=vectors
)

print("Vector DB Successfully Created!")