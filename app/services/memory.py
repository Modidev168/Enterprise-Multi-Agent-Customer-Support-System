from functools import lru_cache
import hashlib , json , time
from time import time
from pinecone import Pinecone ,ServerlessSpec
from app.config import settings
from app.db import policies

DIM = 1024

def client():
    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is required")
    return Pinecone(api_key=settings.pinecone_api_key)

def ensure_index():
    """Ensure the Pinecone index exists and is configured with the correct dimensions and metric."""
    pc = client()
    if settings.pinecone_index not in pc.list_indexes():
        pc.create_index(
            name=settings.pinecone_index,
            spec=ServerlessSpec(
                cloud=settings.pinecone_cloud,
                region=settings.pinecone_region
            ),
            dimensions = DIM,
            metric = "cosine"
        )
    for _ in range(60):
        info = pc.describe_index(settings.pinecone_index)
        if info.dimensions != DIM:
            raise RuntimeError(f"Pinecone index {settings.pinecone_index} has incorrect dimensions: {info.dimensions}")
        if info.status.get("ready"):
            return pc.Index(settings.pinecone_index)
        time.sleep(2)
    raise RuntimeError(f"Pinecone index {settings.pinecone_index} is not ready after 120 seconds")

@lru_cache(maxsize=1)
def index():
    return ensure_index()

def embedding(texts):
    """Generate embeddings for a list of texts using the configured Bedrock model."""
    from app.services.aws_client import bedrock_runtime_client
    body = json.dumps({"inputText": texts,"dimension": DIM, "normalize": True})
    response = bedrock_runtime_client().invoke_model(
        modelId=settings.bedrock_embed_model,
        contentType="application/json",
        accept="application/json",
        body=body
    )
    result = json.loads(response["body"].read())["embeddings"]
    if len(result) != DIM:
        raise RuntimeError(f"Expected embedding dimension {DIM}, but got {len(result)}")
    return result

def seed_policies(docs):
    from app.db import policies
    """Seed the Pinecone index with embeddings for the knowledge documents."""
    idx = index()
    for doc in docs:
        content = f"{doc['title']}\n\n{doc['body']}"
        idx.upsert(vectors=[{
            "id": doc["id"],
            "values": embedding([content]),
            "metadata": {"text": content , "title": doc["title"]},
            "namespace":"company_policies",
        }])
    return {"indexed": len(docs), "namespace": "company_policies"}

def search_policies(query, top_k = 5):
    """Search the Pinecone Database for Search policies"""
    idx = index()
    result = idx.query(top_k=top_k,include_metadata=True,vector=embedding(query),namespace="company-polices")
    return [m.metadata['text'] for m in result.matches if m.metadata and m.metadata.get('text')]

def upsert_fact(thread_id,key,value):
    """Stable vector ID overwrites old preference when updated; scoped by thread."""
    text = f'{key}: {value}'
    vector_id = hashlib.sha256(f'{thread_id}:{key}'.encode()).hexdigest()
    index().upsert(vectors=[{'id': vector_id, 'values': embedding(text),
                             'metadata': {'text': text, 'thread_id': thread_id, 'key': key}}],
                   namespace='customer-memory')
def search_memory(thread_id,question,top_k=5):
    query = index().query(top_k = top_k,namespace="customer-memory",vector=embedding(question),include_metadata=True)
    return [m.metadata["text"] for m in query.matches if m.metadata and m.metadata.get("text")]