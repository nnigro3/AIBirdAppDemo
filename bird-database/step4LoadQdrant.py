import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import json, uuid

"""
TO Run this you have to run Qdrant in docker
"""


# Start Qdrant locally (or use Qdrant Cloud)
# docker run -p 6333:6333 qdrant/qdrant
client = QdrantClient("localhost", port=6333)

COLLECTION = "birds"
VECTOR_SIZE = 512  # CLIP ViT-B/32 output size



info = client.get_collection("birds")
print(f"Points in collection: {info.points_count}")

# Preview first 5 entries
results = client.scroll(collection_name="birds", limit=5)
for point in results[0]:
    print(f"  {point.payload['common_name']} - {point.payload['description'][:80]}")


# Delete collection if it exists, then recreate fresh
if client.collection_exists(COLLECTION):
    client.delete_collection(COLLECTION)
    print(f"Deleted existing '{COLLECTION}' collection")

client.create_collection(
    collection_name=COLLECTION,
    vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
)
print(f"Created fresh '{COLLECTION}' collection")

# Create collection
if not client.collection_exists(COLLECTION):
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
    )

# Load enriched birds
with open("birds_with_embeddings.json") as f:
    birds = json.load(f)

sizes = set(len(b["embedding"]) for b in birds)
print(f"Unique embedding sizes found: {sizes}")
print(f"Total birds: {len(birds)}")


# Upsert into Qdrant
points = [
    PointStruct(
        id=i,
        vector=np.array(bird["embedding"]).flatten().tolist(),  # force flat 512-dim vector
        payload={
            "species_code":    bird["species_code"],
            "common_name":     bird["common_name"],
            "scientific_name": bird["scientific_name"],
            "order":           bird["order"],
            "family":          bird["family"],
            "description":     bird["description"][:500],
        }
    )
    for i, bird in enumerate(birds)
]

# Batch upsert to stay under Qdrant's 32MB payload limit
def batch_upsert(client, collection_name, points, batch_size=50):
    for i in range(0, len(points), batch_size):
        batch = points[i:i + batch_size]
        client.upsert(collection_name=collection_name, points=batch)
        print(f"Uploaded points {i} to {i + len(batch)}")

batch_upsert(client, COLLECTION, points)
print(f"Loaded {len(points)} birds into Qdrant!")