import torch
import numpy as np
from transformers import CLIPProcessor, CLIPModel
import json

# Load CLIP model
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
model.eval()

with open("birds_enriched.json") as f:
    birds = json.load(f)


def embed_text(text):
    inputs = processor(text=[text], return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        features = model.get_text_features(**inputs)
    
    # If transformers returns a model output object instead of a tensor, extract it
    if hasattr(features, 'pooler_output'):
        features = features.pooler_output
    elif hasattr(features, 'last_hidden_state'):
        features = features.last_hidden_state[:, 0, :]  # take CLS token

    # Normalize and return flat 512-dim list
    embedding = features / features.norm(dim=-1, keepdim=True)
    return embedding[0].numpy().tolist()

print("Generating embeddings...")
for bird in birds:
    # Combine name + description for richer embedding
    full_text = f"{bird['common_name']} ({bird['scientific_name']}): {bird['description']}"
    bird["embedding"] = embed_text(full_text)

with open("birds_with_embeddings.json", "w") as f:
    json.dump(birds, f)

print("Done! Embeddings generated.")