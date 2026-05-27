from langchain_core.prompts import PromptTemplate
from langchain_community.llms import CTransformers
from langchain.chains import RetrievalQA
from langchain_community.embeddings import SentenceTransformerEmbeddings
from fastapi import FastAPI, Request, Form, Response
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.encoders import jsonable_encoder
from qdrant_client import QdrantClient
from langchain_community.vectorstores import Qdrant
import os
import json
from langchain.retrievers import BM25Retriever, EnsembleRetriever
import pickle
from sentence_transformers import CrossEncoder


app = FastAPI()
templates = Jinja2Templates(directory="templates")
#app.mount("/static", StaticFiles(directory="static"), name="static")

local_llm = "models/epfl-llm-meditron-7b-Q4_K_M.gguf"

with open("chunks.pkl", "rb") as f:
    texts = pickle.load(f)

config = {
'max_new_tokens': 1024,
'context_length': 2048,
'repetition_penalty': 1.1,
'temperature': 0.1,
'top_k': 50,    
'top_p': 0.9,
'stream': True,
'threads': int(os.cpu_count() / 2)
}

llm = CTransformers(
    model=local_llm,
    model_type="llama",
    lib="avx2",
    **config
)

print("LLM Initialized....")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

prompt_template = """Use the following pieces of information to answer the user's question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context: {context}
Question: {question}

Only return the helpful answer below and nothing else.
Helpful answer:
"""

embeddings = SentenceTransformerEmbeddings(model_name="NeuML/pubmedbert-base-embeddings")

url = "http://qdrant:6333"

client = QdrantClient(
    url=url, prefer_grpc=False
)

db = Qdrant(client=client, embeddings=embeddings, collection_name="vector_db")

prompt = PromptTemplate(template=prompt_template, input_variables=['context', 'question'])



vector_retriever = db.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,
        "fetch_k": 10
    }
)
bm25_retriever = BM25Retriever.from_documents(texts)
bm25_retriever.k = 5

hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.4, 0.6]
)

def rerank_documents(query, docs, top_k=3):

    pairs = [(query, doc.page_content) for doc in docs]

    scores = reranker.predict(pairs)

    scored_docs = list(zip(docs, scores))

    scored_docs = sorted(
        scored_docs,
        key=lambda x: x[1],
        reverse=True
    )

    return [doc for doc, score in scored_docs[:top_k]]

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/get_response")
async def get_response(query: str = Form(...)):
    try:

        docs = hybrid_retriever.get_relevant_documents(query)

        reranked_docs = rerank_documents(query, docs)

        context = "\n\n".join(
            [doc.page_content for doc in reranked_docs]
        )

        final_prompt = prompt.format(
            context=context,
            question=query
        )

        answer = llm(final_prompt)

        source_document = reranked_docs[0].page_content

        doc = reranked_docs[0].metadata.get(
            "source",
            "Unknown"
        )

        response_data = {
            "answer": answer,
            "source_document": source_document,
            "doc": doc
        }

        return response_data

    except Exception as e:
        print("ERROR:", str(e))
        return {"error": str(e)}