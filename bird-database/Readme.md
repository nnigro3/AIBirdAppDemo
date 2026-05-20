The bird-database project is optional to run. You can just run loadQdrantWithBirdData.py in the setup folder of the bird-backend project to achive the same thing.

The python scripts will get data from ebirds and wikipedia, convert it to cip embeddings and store it in a Qdrant database that the backend can run against.

This is meant to be an example of vectorizing data so that it can be used in a RAG pipeline.

A breif overview of the technolgies used"

Data Collection & Enrichment

eBird API was the starting point for all bird data. Cornell Lab's eBird project maintains a taxonomy of ~17,000 species with standardized species codes, scientific names, family and order classifications, and recent sighting observations with GPS coordinates. You hit two endpoints — the taxonomy endpoint for species metadata and the recent observations endpoint for location data.


Wikipedia REST API filled in the visual descriptions that eBird doesn't provide. Rather than using the third-party wikipedia Python package (which turned out to be unreliable for obscure species), you ended up calling Wikipedia's /api/rest_v1/page/summary/ endpoint directly with requests, trying multiple search strategies per species (common name, common name + "bird", scientific name) until a substantive description was found. For species with no Wikipedia presence at all — mostly obscure South American Tinamous — descriptions were hand-authored and hardcoded.

Vector Embeddings

CLIP (Contrastive Language–Image Pretraining) from OpenAI, specifically the ViT-B/32 variant loaded via HuggingFace transformers, is the core of the similarity search. CLIP is unique because it was trained on image-text pairs, meaning its text and image embeddings live in the same vector space — a photo of a bird and a text description of that bird will have similar vectors. This is what makes the search work across both modalities.

Each bird's combined text (common name + scientific name + description) was encoded into a 512-dimensional float vector. Along the way you hit a series of embedding shape bugs — nested lists, wrong tensor extraction, BaseModelOutputWithPooling objects instead of raw tensors — all resolved by explicitly normalizing with features / features.norm(dim=-1, keepdim=True) and using hasattr checks to handle different transformer output formats.
PyTorch provided the tensor operations underneath CLIP, and HuggingFace Transformers provided the model loading and processor utilities.

Vector Database

Qdrant is an open-source vector database purpose-built for similarity search. You ran it locally via Docker on port 6333. Each bird was stored as a PointStruct containing the 512-dim CLIP embedding as the vector and the species metadata (common name, scientific name, order, family, description) as the payload.

You hit several Qdrant-specific issues along the way: the deprecated recreate_collection method (replaced with collection_exists + create_collection), a 32MB payload size limit requiring batch upserts of 50 records at a time, and the client.search() deprecation (replaced with client.query_points()). At query time, Qdrant returns the top-K nearest neighbors by cosine similarity, which become the candidates passed to Claude.