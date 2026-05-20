import base64
import re
import io
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
from flask import Flask, render_template, request, jsonify
from transformers import CLIPProcessor, CLIPModel
from qdrant_client import QdrantClient
from anthropic import Anthropic
from PIL import Image
import requests

"""
For the second example we use a Function Call to get claude to format it's output in a way that makes it easier for 
us to create the wikipedia links

The schema for the function is defined as IDENTIFICATION_TOOL

and this is refrenced by claude when running our prompt

response = claude.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        tools=[IDENTIFICATION_TOOL],
        tool_choice={"type": "any"},
        messages=[{"role": "user", "content": content}]
    )


"""

app = Flask(__name__)

# ── Model + client initialization ─────────────────────────────────────────────

print("Loading models...")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model.eval()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
clip_model = clip_model.to(DEVICE)
print(f"CLIP running on: {DEVICE}")

qdrant = QdrantClient("localhost", port=6333)
claude = Anthropic()

COLLECTION = "birds"

wiki_session = requests.Session()
wiki_session.headers.update({"User-Agent": "BirdIdentifierApp/1.0"})

executor = ThreadPoolExecutor(max_workers=6)

wikipedia_url_cache: dict = {}
cache_lock = threading.Lock()


# ── Function schema ────────────────────────────────────────────────────────────
#
# This replaces the 12-pattern regex in extract_top_match_name.
# Claude fills in this schema directly — the result is always structured,
# always typed, and never needs parsing.

"""
 This is the core of function schemas. Instead of prompting Claude to format its answer in a specific way and then 
 parsing that format, you declare exactly what fields you want, their types, allowed enum values, and which are required.
 Claude treats this as a contract and fills it in reliably.
"""

IDENTIFICATION_TOOL = {
    "name": "submit_bird_identification",
    "description": (
        "Submit the final bird identification result. Call this once you have "
        "analyzed the candidate species and determined the most likely match."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "common_name": {
                "type": "string",
                "description": "Common name of the identified bird, e.g. 'American Robin'"
            },
            "scientific_name": {
                "type": "string",
                "description": "Scientific name of the identified bird, e.g. 'Turdus migratorius'"
            },
            "confidence": {
                "type": "string",
                "enum": ["Very High", "High", "Medium", "Low"],
                "description": "Confidence level of the identification"
            },
            "is_in_candidates": {
                "type": "boolean",
                "description": "True if the identified bird is one of the Qdrant candidates, False if Claude identified a different species"
            },
            "key_features": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Visual or behavioral features that support this identification"
            },
            "why_others_unlikely": {
                "type": "string",
                "description": "Brief explanation of why the other candidate species are less likely"
            },
            "additional_notes": {
                "type": "string",
                "description": "Extra context about the species — habitat, range, behavior, or seasonal notes"
            },
            "reasoning": {
                "type": "string",
                "description": "Full step-by-step reasoning that led to this identification"
            }
        },
        "required": [
            "common_name",
            "scientific_name",
            "confidence",
            "is_in_candidates",
            "key_features",
            "reasoning"
        ]
    }
}


# ── Utility functions ──────────────────────────────────────────────────────────

def name_to_wikipedia_url(name: str) -> str:
    """Convert a bird name to a best-guess Wikipedia URL without an HTTP call."""
    name = re.sub(r'\(.*?\)', '', name).strip().replace("*", "").strip()
    slug = "_".join(word.capitalize() for word in name.split())
    return f"https://en.wikipedia.org/wiki/{slug}"


def get_wikipedia_url(common_name: str, scientific_name: str) -> str:
    """
    Look up the Wikipedia URL for a bird.
    Cached in memory — repeat lookups within the Flask process lifetime are free.
    """
    cache_key = common_name.lower()
    with cache_lock:
        if cache_key in wikipedia_url_cache:
            return wikipedia_url_cache[cache_key]

    base_name = common_name.split("(")[0].strip()
    attempts = [base_name, base_name + " bird", scientific_name]
    result_url = None

    for query in attempts:
        try:
            url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(query)}"
            resp = wiki_session.get(url, timeout=5)
            if resp.status_code == 200:
                page_url = resp.json().get("content_urls", {}).get("desktop", {}).get("page")
                if page_url:
                    result_url = page_url
                    break
        except Exception:
            continue

    if not result_url:
        result_url = name_to_wikipedia_url(base_name)

    with cache_lock:
        wikipedia_url_cache[cache_key] = result_url

    return result_url


def get_wikipedia_urls_parallel(candidates) -> list:
    """Fetch Wikipedia URLs for all candidates concurrently."""
    futures = {
        executor.submit(
            get_wikipedia_url,
            c.payload["common_name"],
            c.payload["scientific_name"]
        ): i
        for i, c in enumerate(candidates)
    }
    urls = [""] * len(candidates)
    for future in as_completed(futures):
        idx = futures[future]
        try:
            urls[idx] = future.result()
        except Exception:
            urls[idx] = name_to_wikipedia_url(candidates[idx].payload["common_name"])
    return urls


# ── CLIP embedding ─────────────────────────────────────────────────────────────

def _extract_and_normalize(features) -> torch.Tensor:
    if hasattr(features, 'pooler_output'):
        features = features.pooler_output
    elif hasattr(features, 'last_hidden_state'):
        features = features.last_hidden_state[:, 0, :]
    return features / features.norm(dim=-1, keepdim=True)


def get_clip_embedding(text=None, images=None) -> list:
    embeddings = []
    with torch.no_grad():
        if text:
            inputs = clip_processor(
                text=[text], return_tensors="pt", padding=True, truncation=True
            )
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            embeddings.append(_extract_and_normalize(clip_model.get_text_features(**inputs))[0])

        if images:
            for image in images:
                inputs = clip_processor(images=image, return_tensors="pt")
                inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
                embeddings.append(_extract_and_normalize(clip_model.get_image_features(**inputs))[0])

    if not embeddings:
        raise ValueError("At least one of text or images must be provided.")

    stacked = torch.stack(embeddings)
    combined = stacked.mean(dim=0)
    combined = combined / combined.norm()
    return combined.cpu().numpy().tolist()


# ── Qdrant retrieval ───────────────────────────────────────────────────────────

def retrieve_candidates(text=None, images=None, top_k=5):
    vector = get_clip_embedding(text=text, images=images)
    return qdrant.query_points(
        collection_name=COLLECTION,
        query=vector,
        limit=top_k
    ).points


# ── Context builder ────────────────────────────────────────────────────────────

def build_context(candidates, urls: list) -> str:
    lines = []
    for i, r in enumerate(candidates):
        p = r.payload
        lines.append(
            f"Candidate {i+1} (similarity: {r.score:.2f}):\n"
            f"  Common name:     {p['common_name']}\n"
            f"  Scientific name: {p['scientific_name']}\n"
            f"  Order:           {p['order']}\n"
            f"  Family:          {p['family']}\n"
            f"  Description:     {p['description']}\n"
            f"  Wikipedia:       {urls[i]}"
        )
    return "\n\n".join(lines)


# ── Tool result parser ─────────────────────────────────────────────────────────

def parse_tool_result(response) -> dict:
    """
    Extract the submitted identification from Claude's tool use response.

    Claude's response contains a mix of content blocks. We look for the
    tool_use block named 'submit_bird_identification' and return its input
    dict directly — no regex, no string parsing.
    """
    for block in response.content:
        if block.type == "tool_use" and block.name == "submit_bird_identification":
            return block.input

    # Fallback: if Claude returned text instead of a tool call, surface it
    for block in response.content:
        if block.type == "text" and block.text.strip():
            return {
                "common_name": "Unknown",
                "scientific_name": "Unknown",
                "confidence": "Low",
                "is_in_candidates": False,
                "key_features": [],
                "reasoning": block.text,
                "why_others_unlikely": "",
                "additional_notes": ""
            }

    raise ValueError("Claude did not return a tool call or text response.")


# ── Format structured result for the frontend ──────────────────────────────────

def format_identification(identification: dict) -> str:
    """
    Convert the structured tool result back into readable markdown
    for display in the frontend result-text div.
    """
    name = identification.get("common_name", "Unknown")
    sci = identification.get("scientific_name", "")
    confidence = identification.get("confidence", "")
    features = identification.get("key_features", [])
    reasoning = identification.get("reasoning", "")
    why_others = identification.get("why_others_unlikely", "")
    notes = identification.get("additional_notes", "")

    lines = [
        f"**1. Most Likely Match**",
        f"The bird is a **{name}** (*{sci}*) — Confidence: **{confidence}**",
        "",
        f"**2. Key Identifying Features**",
    ]
    for feature in features:
        lines.append(f"- {feature}")

    if why_others:
        lines += ["", "**3. Why Other Candidates Are Less Likely**", why_others]

    if notes:
        lines += ["", "**4. Additional Notes**", notes]

    return "\n".join(lines)


# ── RAG pipeline ───────────────────────────────────────────────────────────────

def identify_bird_rag(text=None, images=None, images_b64=None, image_media_types=None):
    """
    Full RAG pipeline using function schemas:
      embed → retrieve → parallel Wikipedia lookup → Claude tool call → structured result

    Claude is given the IDENTIFICATION_TOOL schema and must call it to submit
    its answer. The result arrives as a typed dict — no regex extraction needed.
    """
    # Step 1: Embed + retrieve
    candidates = retrieve_candidates(text=text, images=images)

    # Step 2: Parallel Wikipedia URL fetch
    urls = get_wikipedia_urls_parallel(candidates)
    context = build_context(candidates, urls)

    # Step 3: Build prompt
    has_images = bool(images_b64)
    if has_images and text:
        basis = "the images provided and the user's description,"
    elif has_images:
        basis = "the images provided,"
    else:
        basis = "the user's description,"

    query_description = f'The user described the bird as: "{text}"\n\n' if text else ""

    prompt = f"""You are an expert ornithologist helping identify a bird.

{query_description}Here are the top candidate species retrieved from a bird database:

{context}

Based on {basis} and the candidate species above, analyze the evidence and call the \
submit_bird_identification tool with your final identification.

If the bird matches one of the candidates, set is_in_candidates to true.
If none of the candidates are correct and you can identify the bird from the image or \
description, set is_in_candidates to false and provide the correct species.
If multiple images are provided, consider all of them together."""

    content = [{"type": "text", "text": prompt}]

    if images_b64:
        for b64, media_type in zip(images_b64, image_media_types):
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": media_type, "data": b64}
            })

    # Step 4: Call Claude with the tool schema
    # tool_choice="any" forces Claude to call the tool rather than responding in text
    response = claude.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        tools=[IDENTIFICATION_TOOL],
        tool_choice={"type": "any"},
        messages=[{"role": "user", "content": content}]
    )

    # Step 5: Extract structured result from tool call — no regex
    identification = parse_tool_result(response)

    return identification, candidates, urls


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/identify", methods=["POST"])
def identify():
    text = request.form.get("description", "").strip() or None
    image_files = [f for f in request.files.getlist("images") if f.filename]

    if not text and not image_files:
        return jsonify({"error": "Please provide a text description or at least one image."}), 400

    pil_images, images_b64, image_media_types = [], [], []

    for image_file in image_files:
        image_bytes = image_file.read()
        pil_images.append(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
        images_b64.append(base64.standard_b64encode(image_bytes).decode("utf-8"))
        ext = image_file.filename.split(".")[-1].lower()
        image_media_types.append("image/jpeg" if ext in ["jpg", "jpeg"] else f"image/{ext}")

    try:
        identification, candidates, urls = identify_bird_rag(
            text=text,
            images=pil_images or None,
            images_b64=images_b64 or None,
            image_media_types=image_media_types or None,
        )

        # Top match Wikipedia URL — use candidate URL if matched, else construct one
        top_match_url = None
        common_name = identification.get("common_name", "")

        if identification.get("is_in_candidates"):
            for i, c in enumerate(candidates):
                if (common_name.lower() in c.payload["common_name"].lower() or
                        c.payload["common_name"].lower() in common_name.lower()):
                    top_match_url = urls[i]
                    break

        if not top_match_url:
            # Either not in candidates or match failed — look up or construct URL
            top_match_url = get_wikipedia_url(
                common_name,
                identification.get("scientific_name", "")
            )

        candidate_list = [
            {
                "name": c.payload["common_name"],
                "scientific": c.payload["scientific_name"],
                "score": round(c.score, 2),
                "description": c.payload["description"],
                "wikipedia_url": urls[i],
            }
            for i, c in enumerate(candidates)
        ]

        return jsonify({
            # Formatted markdown string for the result-text div
            "result": format_identification(identification),
            # Raw structured data — available for future use (e.g. agentic loop)
            "identification": identification,
            "candidates": candidate_list,
            "top_match_url": top_match_url,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)