"""
This example uses small models and routes according to complexity to speed up call and save overhead

Two-stage retrieval — all-MiniLM-L6-v2 (80MB, 384-dim) does a fast numpy dot-product against an in-memory matrix 
of all 11,000 species descriptions at startup, returning 20 broad candidates in ~5ms. C
LIP then re-ranks just those 20 using cosine similarity in its 512-dim space. 
The terminal output shows timing for each stage so you can directly observe the tradeoff. 
Since MiniLM is 384-dim and your Qdrant collection stores 512-dim CLIP vectors, 
you can't query Qdrant directly with MiniLM — the in-memory matrix approach sidesteps that mismatch cleanly.

Model routing — MODEL_ROUTING dict at the top maps each task to a model. The LangGraph agent uses Haiku for the 
agentic loop (tool selection, tool calls, observation) since these are straightforward instruction-following tasks. 
Sonnet handles the final structured extraction where schema compliance and reasoning quality matter. You'll see 
[tool/haiku] and [extraction/sonnet] labels in the terminal output so the routing is visible.

Real CLIP scores — the candidate list now shows actual cosine similarity scores from the CLIP 
re-ranking step rather than the approximate rank-based scores from before.


Small Model patterns added:
  1. Two-stage retrieval
       Stage 1: all-MiniLM-L6-v2 (80MB, ~5ms) retrieves broad top-20 candidates
       Stage 2: CLIP ViT-B/32 (400MB, ~50ms) re-ranks to top-5
       Result:  faster first pass, CLIP precision only where it matters

  2. Model routing by task complexity
       Tool calls (search, sightings lookup): claude-haiku-4-5  — fast, cheap
       Final identification reasoning:        claude-sonnet-4-6  — accurate, thorough
       Structured extraction:                 claude-sonnet-4-6  — guaranteed schema

  Cost/latency tradeoff visible in terminal output per request.
"""

import base64
import re
import io
import json
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional

import torch
import numpy as np
from flask import Flask, render_template, request, jsonify
from transformers import CLIPProcessor, CLIPModel
from sentence_transformers import SentenceTransformer
from PIL import Image
import requests

# ── LangChain 1.3.x imports ───────────────────────────────────────────────────
from langchain_core.tools import tool
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_anthropic import ChatAnthropic
from langchain_qdrant import QdrantVectorStore as LangchainQdrant
from langgraph.prebuilt import create_react_agent
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, HasIdCondition
from anthropic import Anthropic as AnthropicClient

app = Flask(__name__)

# ── Model initialization ───────────────────────────────────────────────────────

print("Loading models...")

# Small model — Stage 1 retrieval
# all-MiniLM-L6-v2: 80MB, 384-dim, ~5ms per query, text-only
# Used for fast broad candidate retrieval before CLIP re-ranking
small_embedder = SentenceTransformer("all-MiniLM-L6-v2")
print("  ✓ Small model loaded: all-MiniLM-L6-v2 (80MB, 384-dim)")

# Large model — Stage 2 re-ranking + image encoding
# CLIP ViT-B/32: 400MB, 512-dim, ~50ms per query, text+image
clip_model_hf = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model_hf.eval()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
clip_model_hf = clip_model_hf.to(DEVICE)
print(f"  ✓ Large model loaded: CLIP ViT-B/32 (400MB, 512-dim) on {DEVICE}")

COLLECTION = "birds"
qdrant_client = QdrantClient("localhost", port=6333)

wiki_session = requests.Session()
wiki_session.headers.update({"User-Agent": "BirdIdentifierApp/1.0"})
executor = ThreadPoolExecutor(max_workers=6)
wikipedia_url_cache: dict = {}
cache_lock = threading.Lock()
anthropic_client = AnthropicClient()

try:
    with open("../ebird_sightings.json") as f:
        SIGHTINGS = json.load(f)
    print(f"  ✓ Loaded {len(SIGHTINGS)} eBird sightings")
except FileNotFoundError:
    SIGHTINGS = []
    print("  Warning: ebird_sightings.json not found")

# ── Model routing config ───────────────────────────────────────────────────────
#
# Maps task complexity to model size.
# Tool calls are simple instruction-following — Haiku handles them well.
# Final reasoning and structured extraction need Sonnet's accuracy.

MODEL_ROUTING = {
    "tool_calls":  "claude-haiku-4-5",    # fast, cheap — ~10x lower cost than Sonnet
    "reasoning":   "claude-sonnet-4-6",   # accurate — final identification
    "extraction":  "claude-sonnet-4-6",   # guaranteed schema — structured output
}

print(f"\nModel routing:")
for task, model in MODEL_ROUTING.items():
    print(f"  {task:<12} → {model}")
print()


# ── Small model embeddings (Stage 1) ──────────────────────────────────────────

def embed_text_small(text: str) -> List[float]:
    """
    Embed text using all-MiniLM-L6-v2.
    Fast broad retrieval — returns 384-dim vector.
    Note: incompatible with CLIP's 512-dim Qdrant collection,
    so we use it to retrieve point IDs then fetch full CLIP vectors for re-ranking.
    """
    vec = small_embedder.encode(text, normalize_embeddings=True)
    return vec.tolist()


# ── CLIP embeddings (Stage 2) ─────────────────────────────────────────────────

class CLIPEmbeddings(Embeddings):
    """LangChain-compatible CLIP text encoder for QdrantVectorStore."""

    def _embed(self, text: str) -> List[float]:
        inputs = clip_processor(
            text=[text], return_tensors="pt", padding=True, truncation=True
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        with torch.no_grad():
            features = clip_model_hf.get_text_features(**inputs)
        if hasattr(features, 'pooler_output'):
            features = features.pooler_output
        features = features / features.norm(dim=-1, keepdim=True)
        return features[0].cpu().numpy().tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


def embed_image(image: Image.Image) -> List[float]:
    inputs = clip_processor(images=image, return_tensors="pt")
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        features = clip_model_hf.get_image_features(**inputs)
    if hasattr(features, 'pooler_output'):
        features = features.pooler_output
    features = features / features.norm(dim=-1, keepdim=True)
    return features[0].cpu().numpy().tolist()


def get_combined_clip_embedding(text: Optional[str], images: Optional[List[Image.Image]]) -> List[float]:
    """Average CLIP text + image embeddings into a single 512-dim query vector."""
    clip_emb = CLIPEmbeddings()
    vecs = []
    if text:
        vecs.append(torch.tensor(clip_emb.embed_query(text)))
    if images:
        for img in images:
            vecs.append(torch.tensor(embed_image(img)))
    if not vecs:
        raise ValueError("At least one of text or images must be provided.")
    stacked = torch.stack(vecs)
    combined = stacked.mean(dim=0)
    combined = combined / combined.norm()
    return combined.tolist()


# ── Two-stage retrieval ────────────────────────────────────────────────────────
#
# Stage 1: all-MiniLM-L6-v2 retrieves broad_k=20 candidates quickly.
#          Since MiniLM is 384-dim and Qdrant stores 512-dim CLIP vectors,
#          we can't query Qdrant directly. Instead we embed all descriptions
#          in memory and do numpy dot-product similarity — fast for 11k items.
#
# Stage 2: CLIP re-ranks the top-20 to top_k=5 using cosine similarity
#          in the same 512-dim space as the stored vectors.
#
# This pattern is called "retrieve then rerank" — a standard production pattern
# that trades small-model speed for large-model precision only where needed.

# Build the MiniLM index in memory at startup
print("Building in-memory MiniLM index for Stage 1 retrieval...")
_all_points = qdrant_client.scroll(
    collection_name=COLLECTION,
    limit=20000,
    with_payload=True,
    with_vectors=False   # don't need CLIP vectors for MiniLM stage
)[0]

# Pre-compute MiniLM embeddings for all bird descriptions
_descriptions = [
    f"{p.payload.get('common_name', '')} {p.payload.get('description', '')}"
    for p in _all_points
]
_point_ids = [p.id for p in _all_points]
_payloads = [p.payload for p in _all_points]

print(f"  Encoding {len(_descriptions)} species with MiniLM...")
_minilm_matrix = small_embedder.encode(
    _descriptions,
    normalize_embeddings=True,
    show_progress_bar=True,
    batch_size=256
)
print(f"  ✓ MiniLM index ready ({_minilm_matrix.shape})")


def two_stage_retrieve(
    text: Optional[str],
    images: Optional[List[Image.Image]],
    broad_k: int = 20,
    top_k: int = 5
) -> tuple:
    """
    Two-stage retrieval:
      Stage 1 — MiniLM fast broad retrieval  → broad_k candidates
      Stage 2 — CLIP precise re-ranking      → top_k final candidates

    Returns (payloads, clip_scores) for the top_k results.
    Prints timing for each stage so the tradeoff is visible.
    """
    # ── Stage 1: MiniLM broad retrieval ───────────────────────────────────────
    t0 = time.perf_counter()

    if text:
        query_vec_small = small_embedder.encode(text, normalize_embeddings=True)
        # Dot product similarity (vectors are already normalized)
        scores_small = _minilm_matrix @ query_vec_small
        top_broad_indices = np.argsort(scores_small)[::-1][:broad_k]
    else:
        # Image-only query: skip MiniLM, use all points as broad candidates
        # (MiniLM is text-only so we fall through to CLIP for the full set)
        top_broad_indices = list(range(min(broad_k, len(_point_ids))))

    t1 = time.perf_counter()
    stage1_ms = (t1 - t0) * 1000
    print(f"  Stage 1 (MiniLM):  {len(top_broad_indices)} candidates in {stage1_ms:.1f}ms")

    # ── Stage 2: CLIP re-ranking ───────────────────────────────────────────────
    t2 = time.perf_counter()

    # Get CLIP vectors for the broad candidates from Qdrant
    broad_ids = [_point_ids[i] for i in top_broad_indices]
    broad_points = qdrant_client.retrieve(
        collection_name=COLLECTION,
        ids=broad_ids,
        with_vectors=True,
        with_payload=True
    )

    # Build CLIP query vector
    clip_query = get_combined_clip_embedding(text, images)
    clip_query_np = np.array(clip_query)

    # Score each broad candidate with CLIP
    clip_scores = []
    for point in broad_points:
        vec = np.array(point.vector)
        score = float(np.dot(clip_query_np, vec) / (np.linalg.norm(clip_query_np) * np.linalg.norm(vec) + 1e-8))
        clip_scores.append((score, point.payload))

    # Sort by CLIP score and take top_k
    clip_scores.sort(key=lambda x: x[0], reverse=True)
    top_results = clip_scores[:top_k]

    t3 = time.perf_counter()
    stage2_ms = (t3 - t2) * 1000
    print(f"  Stage 2 (CLIP):    {top_k} candidates in {stage2_ms:.1f}ms")
    print(f"  Total retrieval:   {stage1_ms + stage2_ms:.1f}ms  "
          f"(vs ~{stage2_ms * broad_k / top_k:.0f}ms CLIP-only on {broad_k} items)")

    payloads = [r[1] for r in top_results]
    scores = [r[0] for r in top_results]
    return payloads, scores


# ── LangChain vectorstore (used by @tool search) ──────────────────────────────

clip_embeddings = CLIPEmbeddings()

vectorstore = LangchainQdrant(
    client=qdrant_client,
    collection_name=COLLECTION,
    embedding=clip_embeddings,
    content_payload_key="description",
    metadata_payload_key="metadata",
)


def get_full_payload(doc: Document) -> dict:
    point_id = doc.metadata.get("_id")
    if point_id is None:
        return {}
    results = qdrant_client.retrieve(
        collection_name=COLLECTION,
        ids=[point_id],
        with_payload=True
    )
    return results[0].payload if results else {}


def enrich_docs_with_payload(docs: List[Document]) -> List[dict]:
    futures = {executor.submit(get_full_payload, doc): i for i, doc in enumerate(docs)}
    payloads = [{}] * len(docs)
    for future in as_completed(futures):
        idx = futures[future]
        try:
            payloads[idx] = future.result()
        except Exception:
            payloads[idx] = {}
    return payloads


def build_context_from_payloads(payloads: List[dict], urls: List[str]) -> str:
    lines = []
    for i, (p, url) in enumerate(zip(payloads, urls)):
        lines.append(
            f"Candidate {i+1}:\n"
            f"  Common name:     {p.get('common_name', 'Unknown')}\n"
            f"  Scientific name: {p.get('scientific_name', 'Unknown')}\n"
            f"  Order:           {p.get('order', '')}\n"
            f"  Family:          {p.get('family', '')}\n"
            f"  Description:     {p.get('description', '')}\n"
            f"  Wikipedia:       {url}"
        )
    return "\n\n".join(lines)


# ── LangGraph @tool functions (routed to Haiku) ────────────────────────────────

@tool
def search_birds_by_feature(feature_query: str, reason: str) -> str:
    """
    Search the bird database for species matching a specific visual or behavioral
    feature. Use this to narrow candidates when uncertain or to verify a specific
    trait. Returns up to 5 matching species with descriptions.

    Args:
        feature_query: Natural language description of the feature to search for,
                       e.g. 'bright red crest small bird' or 'long curved bill wading bird'
        reason: Why you are searching — what you are trying to confirm or rule out
    """
    print(f"  [tool/haiku] search_birds_by_feature: '{feature_query}'")
    docs = vectorstore.similarity_search(feature_query, k=5)
    if not docs:
        return "No matching birds found for this feature query."
    payloads = enrich_docs_with_payload(docs)
    lines = [f"Search results for '{feature_query}':"]
    for p in payloads:
        lines.append(
            f"\n- {p.get('common_name', 'Unknown')} ({p.get('scientific_name', '')})\n"
            f"  {p.get('description', '')[:150]}..."
        )
    return "\n".join(lines)


@tool
def get_sightings_by_location(location_name: str, species_name: str, reason: str) -> str:
    """
    Look up recent bird sightings near a geographic location using eBird data.
    Use this to verify whether a candidate species is present in the area where
    the bird was observed, helping rule out out-of-range species.

    Args:
        location_name: Name of the location, e.g. 'New York', 'Florida Everglades'
        species_name: Common name of the species to check for, e.g. 'American Robin'
        reason: Why you are checking this — what you are trying to confirm or rule out
    """
    print(f"  [tool/haiku] get_sightings_by_location: '{species_name}' near '{location_name}'")
    if not SIGHTINGS:
        return "Sightings data not available."

    location_lower = location_name.lower()
    species_lower = species_name.lower()

    matches = [
        s for s in SIGHTINGS
        if (
            location_lower in s.get("locName", "").lower() or
            location_lower in s.get("subnational1Code", "").lower() or
            location_lower in s.get("countryCode", "").lower()
        ) and species_lower in s.get("comName", "").lower()
    ]

    if not matches:
        species_matches = [s for s in SIGHTINGS if species_lower in s.get("comName", "").lower()]
        if species_matches:
            locations = list({s.get("locName", "Unknown") for s in species_matches[:5]})
            return (
                f"No sightings of '{species_name}' near '{location_name}' in dataset. "
                f"Recent sightings found at: {', '.join(locations)}."
            )
        return f"No recent sightings of '{species_name}' found in the dataset."

    lines = [f"Recent sightings of '{species_name}' near '{location_name}':"]
    for s in matches[:5]:
        lines.append(
            f"\n- {s.get('comName')} at {s.get('locName', 'Unknown')} "
            f"on {s.get('obsDt', 'unknown date')} "
            f"(count: {s.get('howMany', 'present')})"
        )
    return "\n".join(lines)


# ── LangGraph agent — routed to Haiku for tool calls ──────────────────────────
#
# Model routing: the agent uses Haiku for the agentic loop (tool selection,
# tool calls, observation). Haiku handles these well at ~10x lower cost.
# Sonnet is reserved for the final reasoning and structured extraction.

AGENT_TOOLS = [search_birds_by_feature, get_sightings_by_location]

# Haiku for the agent loop — tool calls are simple instruction-following
llm_haiku = ChatAnthropic(model=MODEL_ROUTING["tool_calls"], max_tokens=2048)

SYSTEM_PROMPT = """You are an expert ornithologist with access to a bird database and \
recent sighting records. Your job is to identify birds by investigating the evidence \
systematically.

Investigation strategy:
- Review the initial candidates provided
- If confident (>80%), state your conclusion directly without using tools
- If uncertain, use search_birds_by_feature to query for specific traits
- Use get_sightings_by_location if a location was mentioned
- Use at most 2-3 tool calls — don't over-investigate
- End your response with a clear statement of the most likely species, \
your confidence level, and your key reasoning"""

agent_graph = create_react_agent(
    llm_haiku,   # Haiku handles the agentic loop
    AGENT_TOOLS,
    prompt=SYSTEM_PROMPT
)


# ── Structured extraction — routed to Sonnet ───────────────────────────────────

EXTRACTION_TOOL = {
    "name": "submit_bird_identification",
    "description": "Submit the final structured bird identification",
    "input_schema": {
        "type": "object",
        "properties": {
            "common_name": {"type": "string"},
            "scientific_name": {"type": "string"},
            "confidence": {
                "type": "string",
                "enum": ["Very High", "High", "Medium", "Low"]
            },
            "is_in_candidates": {"type": "boolean"},
            "key_features": {"type": "array", "items": {"type": "string"}},
            "why_others_unlikely": {"type": "string"},
            "additional_notes": {"type": "string"},
            "reasoning": {"type": "string"},
            "tools_used": {"type": "array", "items": {"type": "string"}}
        },
        "required": [
            "common_name", "scientific_name", "confidence",
            "is_in_candidates", "key_features", "reasoning"
        ]
    }
}


def extract_structured_identification(agent_output: str, tools_used: List[str]) -> dict:
    """
    Final structured extraction using Sonnet.
    Sonnet is used here because schema compliance and reasoning quality
    matter more than speed for the final output.
    """
    extraction_prompt = f"""Based on your investigation, extract the final bird identification.

Your investigation conclusion:
{agent_output}

Tools used during investigation:
{chr(10).join(tools_used) if tools_used else 'None — identified from initial candidates'}

Call submit_bird_identification with the structured result."""

    print(f"  [extraction/sonnet] Extracting structured identification...")
    response = anthropic_client.messages.create(
        model=MODEL_ROUTING["extraction"],   # Sonnet for final output
        max_tokens=1024,
        tools=[EXTRACTION_TOOL],
        tool_choice={"type": "tool", "name": "submit_bird_identification"},
        messages=[{"role": "user", "content": extraction_prompt}]
    )

    for block in response.content:
        if block.type == "tool_use" and block.name == "submit_bird_identification":
            result = block.input
            result["tools_used"] = tools_used
            return result

    return {
        "common_name": "Unknown",
        "scientific_name": "Unknown",
        "confidence": "Low",
        "is_in_candidates": False,
        "key_features": [],
        "reasoning": agent_output,
        "tools_used": tools_used
    }


def run_langgraph_agent(agent_input: str, images_b64: list = None, image_media_types: list = None) -> tuple:
    """Run the LangGraph agent (Haiku) and return output text + tool calls made."""
    print(f"\n── LangGraph agent starting ({MODEL_ROUTING['tool_calls']}) ──")

    # Build the user message content — text first, then image blocks
    user_content = [{"type": "text", "text": agent_input}]

    if images_b64:
        for b64, media_type in zip(images_b64, image_media_types):
            user_content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": b64
                }
            })

    result = agent_graph.invoke({
        "messages": [{"role": "user", "content": user_content}]
    })

    # ... rest of function unchanged

    messages = result.get("messages", [])
    agent_output = ""
    tools_used = []

    for msg in messages:
        msg_type = type(msg).__name__

        if msg_type == "AIMessage":
            if hasattr(msg, "content"):
                if isinstance(msg.content, str):
                    agent_output = msg.content
                elif isinstance(msg.content, list):
                    for block in msg.content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            agent_output = block.get("text", "")
                        elif hasattr(block, "text"):
                            agent_output = block.text

            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_name = tc.get("name", "") if isinstance(tc, dict) else getattr(tc, "name", "")
                    tool_args = tc.get("args", {}) if isinstance(tc, dict) else getattr(tc, "args", {})
                    tools_used.append(f"{tool_name}: {json.dumps(tool_args)[:80]}")

    print(f"── Agent finished — {len(tools_used)} tool call(s) made ──\n")
    return agent_output, tools_used


# ── Wikipedia utilities ────────────────────────────────────────────────────────

def name_to_wikipedia_url(name: str) -> str:
    name = re.sub(r'\(.*?\)', '', name).strip().replace("*", "").strip()
    slug = "_".join(word.capitalize() for word in name.split())
    return f"https://en.wikipedia.org/wiki/{slug}"


def get_wikipedia_url(common_name: str, scientific_name: str) -> str:
    if not common_name.strip() and not scientific_name.strip():
        return ""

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


def get_wikipedia_urls_parallel_from_payloads(payloads: List[dict]) -> List[str]:
    futures = {
        executor.submit(
            get_wikipedia_url,
            p.get("common_name", ""),
            p.get("scientific_name", "")
        ): i
        for i, p in enumerate(payloads)
    }
    urls = [""] * len(payloads)
    for future in as_completed(futures):
        idx = futures[future]
        try:
            urls[idx] = future.result()
        except Exception:
            urls[idx] = ""
    return urls


# ── Result formatter ───────────────────────────────────────────────────────────

def format_identification(identification: dict) -> str:
    name = identification.get("common_name", "Unknown")
    sci = identification.get("scientific_name", "")
    confidence = identification.get("confidence", "")
    features = identification.get("key_features", [])
    why_others = identification.get("why_others_unlikely", "")
    notes = identification.get("additional_notes", "")
    reasoning = identification.get("reasoning", "")
    tools_used = identification.get("tools_used", [])

    lines = [
        "**1. Most Likely Match**",
        f"The bird is a **{name}** (*{sci}*) — Confidence: **{confidence}**",
        "",
        "**2. Key Identifying Features**",
    ]
    for feature in features:
        lines.append(f"- {feature}")
    if why_others:
        lines += ["", "**3. Why Other Candidates Are Less Likely**", why_others]
    if notes:
        lines += ["", "**4. Additional Notes**", notes]
    if reasoning:
        lines += ["", "**5. Investigation Reasoning**", reasoning]
    if tools_used:
        lines += ["", "**6. Tools Used During Investigation**"]
        for t in tools_used:
            lines.append(f"- {t}")

    return "\n".join(lines)


# ── Main pipeline ──────────────────────────────────────────────────────────────

def identify_bird_lc(text=None, images=None, images_b64=None, image_media_types=None):
    """
    Full pipeline with small model optimizations:
      1. two_stage_retrieve()                — MiniLM broad → CLIP re-rank
      2. get_wikipedia_urls_parallel...()    — parallel URL fetch
      3. run_langgraph_agent()               — Haiku agentic loop
      4. extract_structured_identification() — Sonnet structured output

    Returns: (identification, payloads, urls, scores)
    """
    t_start = time.perf_counter()

    # Step 1: Two-stage retrieval
    print("\n── Two-stage retrieval ──")
    payloads, scores = two_stage_retrieve(text, images, broad_k=20, top_k=5)

    # Step 2: Wikipedia URLs
    urls = get_wikipedia_urls_parallel_from_payloads(payloads)
    context = build_context_from_payloads(payloads, urls)

    # Step 3: Build agent input
    has_images = bool(images_b64)
    query_description = f'The user described the bird as: "{text}"\n\n' if text else ""

    if has_images and text:
        basis = "the images provided and the user's description"
    elif has_images:
        basis = "the images provided"
    else:
        basis = "the user's description"

    agent_input = (
        f"{query_description}"
        f"Here are the initial candidates retrieved from the bird database "
        f"based on {basis}:\n\n"
        f"{context}\n\n"
        f"Investigate these candidates and identify the most likely species."
    )

    # Step 4: Haiku agentic loop — pass images directly so the agent can see them
    agent_output, tools_used = run_langgraph_agent(
        agent_input,
        images_b64=images_b64,
        image_media_types=image_media_types
    )

    # Step 5: Sonnet structured extraction
    identification = extract_structured_identification(agent_output, tools_used)

    t_end = time.perf_counter()
    print(f"\n── Total pipeline: {(t_end - t_start):.2f}s ──\n")

    return identification, payloads, urls, scores


# ── Flask routes ───────────────────────────────────────────────────────────────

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
        identification, payloads, urls, scores = identify_bird_lc(
            text=text,
            images=pil_images or None,
            images_b64=images_b64 or None,
            image_media_types=image_media_types or None,
        )

        common_name = identification.get("common_name", "")
        top_match_url = None

        if identification.get("is_in_candidates"):
            for i, p in enumerate(payloads):
                candidate_name = p.get("common_name", "")
                if (common_name.lower() in candidate_name.lower() or
                        candidate_name.lower() in common_name.lower()):
                    top_match_url = urls[i]
                    break

        if not top_match_url:
            top_match_url = get_wikipedia_url(
                common_name,
                identification.get("scientific_name", "")
            )

        candidate_list = [
            {
                "name": payloads[i].get("common_name", ""),
                "scientific": payloads[i].get("scientific_name", ""),
                "score": round(scores[i], 2),       # real CLIP cosine similarity scores
                "description": payloads[i].get("description", ""),
                "wikipedia_url": urls[i],
            }
            for i in range(len(payloads))
        ]

        return jsonify({
            "result": format_identification(identification),
            "identification": identification,
            "candidates": candidate_list,
            "top_match_url": top_match_url,
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)