import base64
import os
import torch
from flask import Flask, render_template, request, jsonify
from transformers import CLIPProcessor, CLIPModel
from qdrant_client import QdrantClient
from anthropic import Anthropic
from PIL import Image
import requests
import io

"""
The following is an example using a basic RAG pipeline to find a bird based on an image or text description.

The application uses Flask to host a webserver and will run the pipeline for any get requests to /identify

The endpoint expects an Image, test description or both
This input will be coverted into CLIP embeddings and they will query against our data set in Qdrant
The top 5 canidates from Qdrant will be added to our context and injected into our claude prompt

Results from claude will be used to generate our response of the most likely match and wikipedia links to the top match
and all 5 canidates from Qdrant

"""





app = Flask(__name__)

# Initialize models and clients
print("Loading models...")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model.eval()

qdrant = QdrantClient("localhost", port=6333)
claude = Anthropic()

COLLECTION = "birds"

def extract_top_match_name(result_text):
    """Extract the most likely bird name from Claude's response."""
    import re
    patterns = [
        # "The bird in the image is a/an **Name**"
        r"[Tt]he bird in the image is an?\s+\*\*([^*()\n]+?)\*\*",
        # "The bird in the image is a/an Name (without bold)"
        r"[Tt]he bird in the image is an?\s+([A-Z][a-zA-Z\s\-]+?)(?:\s*[\(\*\n,.])",
        # "The bird is a/an **Name**"
        r"[Tt]he bird is an?\s+\*\*([^*()\n]+?)\*\*",
        # "The bird is a/an Name (without bold)"
        r"[Tt]he bird is an?\s+([A-Z][a-zA-Z\s\-]+?)(?:\s*[\(\*\n,.])",
        # "The bird is likely a/an **Name**"
        r"[Tt]he bird is likely an?\s+\*\*([^*()\n]+?)\*\*",
        # "The bird is likely a/an Name (without bold)"
        r"[Tt]he bird is likely an?\s+([A-Z][a-zA-Z\s\-]+?)(?:\s*[\(\*\n,.])",
        # "This bird is a/an **Name**"
        r"[Tt]his bird is an?\s+\*\*([^*()\n]+?)\*\*",
        # "This bird is a/an Name (without bold)"
        r"[Tt]his bird is an?\s+([A-Z][a-zA-Z\s\-]+?)(?:\s*[\(\*\n,.])",
        # "**Most Likely Match**: **Name**"
        r"\*\*Most Likely Match\*\*[:\s]+\*\*([^*\n]+)\*\*",
        # "**Most Likely Match**: Name"
        r"\*\*Most Likely Match\*\*[:\s]+([^\n(*]+)",
        # "most likely match is the **Name**"
        r"most likely match is (?:the\s+)?\*\*([^*\n]+)\*\*",
        # Numbered section: "1. **Most Likely Match**" followed by bird name
        r"1\.\s+\*\*Most Likely Match\*\*[^*]*\*\*([^*\n]+)\*\*",
    ]
    for pattern in patterns:
        match = re.search(pattern, result_text, re.IGNORECASE)
        if match:
            name = match.group(1).strip().strip("*").strip()
            if "none" not in name.lower() and "candidate" not in name.lower():
                return name
    return None


def name_to_wikipedia_url(name):
    """Convert a bird name to a best-guess Wikipedia URL."""
    # Strip anything in parentheses, strip italic markers
    import re
    name = re.sub(r'\(.*?\)', '', name).strip()
    name = name.replace("*", "").strip()
    # Capitalize each word and replace spaces with underscores
    slug = "_".join(word.capitalize() for word in name.split())
    return f"https://en.wikipedia.org/wiki/{slug}"

def get_wikipedia_url(common_name, scientific_name):
    """Look up the Wikipedia URL for a bird using the REST API search."""
    base_name = common_name.split("(")[0].strip()
    attempts = [base_name, base_name + " bird", scientific_name]
    for query in attempts:
        try:
            url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(query)}"
            resp = requests.get(url, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                page_url = data.get("content_urls", {}).get("desktop", {}).get("page")
                if page_url:
                    return page_url
        except Exception:
            continue
    # Fallback: construct a best-guess URL from the name
    fallback = base_name.replace(" ", "_")
    return f"https://en.wikipedia.org/wiki/{fallback}"


"""
This function converts the text or image to embbeddings that can be used by CLIP to search for matches
"""
def get_clip_embedding(text=None, image=None):
    if text and image:
        # Embed both and average them
        text_inputs = clip_processor(text=[text], return_tensors="pt", padding=True, truncation=True)
        image_inputs = clip_processor(images=image, return_tensors="pt")
        with torch.no_grad():
            text_features = clip_model.get_text_features(**text_inputs)
            image_features = clip_model.get_image_features(**image_inputs)
        if hasattr(text_features, 'pooler_output'):
            text_features = text_features.pooler_output
        if hasattr(image_features, 'pooler_output'):
            image_features = image_features.pooler_output
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        combined = (text_features + image_features) / 2
        combined = combined / combined.norm(dim=-1, keepdim=True)
        return combined[0].numpy().tolist()

    elif text:
        inputs = clip_processor(text=[text], return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            features = clip_model.get_text_features(**inputs)
    elif image:
        inputs = clip_processor(images=image, return_tensors="pt")
        with torch.no_grad():
            features = clip_model.get_image_features(**inputs)

    if hasattr(features, 'pooler_output'):
        features = features.pooler_output
    elif hasattr(features, 'last_hidden_state'):
        features = features.last_hidden_state[:, 0, :]

    return (features / features.norm(dim=-1, keepdim=True))[0].numpy().tolist()

"""
This Function Returns the most likely canidate match between the embeddings made from user text/uploaded image 
and what is currently in Qdrant
"""
def retrieve_candidates(text=None, image=None, top_k=5):
    vector = get_clip_embedding(text=text, image=image)
    results = qdrant.query_points(
        collection_name=COLLECTION,
        query=vector,
        limit=top_k
    ).points
    return results


def build_context(candidates, urls=None):
    context = ""
    for i, r in enumerate(candidates):
        p = r.payload
        url = urls[i] if urls else ""
        context += f"""
Candidate {i+1} (similarity: {r.score:.2f}):
  Common name:     {p['common_name']}
  Scientific name: {p['scientific_name']}
  Order:           {p['order']}
  Family:          {p['family']}
  Description:     {p['description']}
  Wikipedia:       {url}
"""
    return context.strip()

"""
This is the main RAG pipeline
1 Convert text/image to CLIP embeddings and retrive the top 5 canidates from QDrant
2 (Non RAG): Return wikipedia links for UI
3 Build context to add to prompt
4 Write Prompt
5 Adds Image to context in Prompt
6 Calls Claude with Prompt
"""
def identify_bird_rag(text=None, image=None, image_data_b64=None, image_media_type=None):
    #1 Retrive top 5 canidates
    candidates = retrieve_candidates(text=text, image=image)
    #2 Wikipedia links
    urls = [get_wikipedia_url(c.payload["common_name"], c.payload["scientific_name"]) for c in candidates]
    #3Build context
    context = build_context(candidates, urls=urls)

    query_description = ""
    if text:
        query_description = f'The user described the bird as: "{text}"\n\n'

    content = [
        {
            "type": "text",
            "text": f"""You are an expert ornithologist helping identify a bird.

{query_description}Here are the top candidate species retrieved from a bird database:

{context}

Based on {"the image provided, the user's description," if (image_data_b64 and text) else "the image provided," if image_data_b64 else "the user's description,"} and the candidate species above, identify the most likely bird species.

Structure your response as follows:
1. **Most Likely Match** — name the top species and confidence level, Always begin your Most Likely Match section with exactly this format: "The bird is a **[Common Name]**" or "The bird is an **[Common Name]**" so the name can be reliably extracted.
2. **Key Identifying Features** — list the features that support this identification
3. **Why Other Candidates Are Less Likely** — briefly explain why the other candidates don't fit as well
4. **Additional Notes** — any extra context about the species, habitat, or behavior

If none of the candidates seem correct, say so clearly and suggest what family or group the bird might belong to."""
        }
    ]

    if image_data_b64:
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": image_media_type,
                "data": image_data_b64
            }
        })

    response = claude.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        messages=[{"role": "user", "content": content}]
    )

    return response.content[0].text, candidates, urls


@app.route("/")
def index():
    return render_template("index.html")

"""
Main route that runs RAG pipeline
Expects text description image file or both
RAG logic all happens in identify_bird_rag
Everything after just returns info for the UI
"""
@app.route("/identify", methods=["POST"])
def identify():
    text = request.form.get("description", "").strip() or None
    image_file = request.files.get("image")

    if not text and not image_file:
        return jsonify({"error": "Please provide a text description or an image."}), 400

    pil_image = None
    image_data_b64 = None
    image_media_type = None

    if image_file:
        image_bytes = image_file.read()
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image_data_b64 = base64.standard_b64encode(image_bytes).decode("utf-8")
        ext = image_file.filename.split(".")[-1].lower()
        image_media_type = "image/jpeg" if ext in ["jpg", "jpeg"] else f"image/{ext}"

    try:
        result, candidates, urls = identify_bird_rag(
            text=text,
            image=pil_image,
            image_data_b64=image_data_b64,
            image_media_type=image_media_type
        )

        # Extract top match and get its Wikipedia URL
        top_match_name = extract_top_match_name(result)
        top_match_url = None
        if top_match_name:
            # Check candidates first to avoid an extra HTTP request
            matched = False
            for i, c in enumerate(candidates):
                if top_match_name.lower() in c.payload["common_name"].lower() or \
                   c.payload["common_name"].lower() in top_match_name.lower():
                    top_match_url = urls[i]
                    matched = True
                    break
            # Fall back to constructed URL for birds not in the candidate list
            if not matched:
                top_match_url = name_to_wikipedia_url(top_match_name)

        candidate_list = [
            {
                "name": c.payload["common_name"],
                "scientific": c.payload["scientific_name"],
                "score": round(c.score, 2),
                "description": c.payload["description"],
                "wikipedia_url": urls[i]
            }
            for i, c in enumerate(candidates)
        ]

        return jsonify({
            "result": result,
            "candidates": candidate_list,
            "top_match_url": top_match_url
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)