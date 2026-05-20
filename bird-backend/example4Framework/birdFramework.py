"""
This example makes use of the LangChain Framework to refactor our application.
It uses build int LangChain functions to replace custom logic making embeddings, 
querying Qdrant, buiding context, and executing our agent

Instead of identify_bird_rag we now have identify_bird_lc



Bird Identifier — LangChain 1.3.1 + LangGraph refactor
LangChain 1.3.x fully migrated agents to LangGraph.
AgentExecutor + create_tool_calling_agent are gone.
Replacements:
  create_tool_calling_agent  →  langgraph.prebuilt.create_react_agent
  AgentExecutor              →  the graph returned by create_react_agent (.invoke())
  langchain.agents           →  langgraph.prebuilt
  langchain.embeddings.base  →  langchain_core.embeddings
  langchain.schema.Document  →  langchain_core.documents.Document
  langchain_community.vectorstores.Qdrant  →  langchain_qdrant.QdrantVectorStore
"""

import base64
import re
import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional

import torch
from flask import Flask, render_template, request, jsonify
from transformers import CLIPProcessor, CLIPModel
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
from anthropic import Anthropic as AnthropicClient

app = Flask(__name__)

# ── Model + client initialization ─────────────────────────────────────────────

print("Loading CLIP model...")
clip_model_hf = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model_hf.eval()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
clip_model_hf = clip_model_hf.to(DEVICE)
print(f"CLIP running on: {DEVICE}")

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
    print(f"Loaded {len(SIGHTINGS)} eBird sightings")
except FileNotFoundError:
    SIGHTINGS = []
    print("Warning: ebird_sightings.json not found")


# ── Custom LangChain Embeddings class ─────────────────────────────────────────

class CLIPEmbeddings(Embeddings):
    """
    LangChain-compatible wrapper around CLIP's text encoder.
    Subclasses langchain_core.embeddings.Embeddings so it works anywhere
    LangChain expects an embeddings provider.
    """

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


def get_combined_embedding(text: Optional[str], images: Optional[List[Image.Image]]) -> List[float]:
    clip_embeddings_instance = CLIPEmbeddings()
    vecs = []
    if text:
        vecs.append(torch.tensor(clip_embeddings_instance.embed_query(text)))
    if images:
        for img in images:
            vecs.append(torch.tensor(embed_image(img)))
    if not vecs:
        raise ValueError("At least one of text or images must be provided.")
    stacked = torch.stack(vecs)
    combined = stacked.mean(dim=0)
    combined = combined / combined.norm()
    return combined.tolist()


# ── LangChain QdrantVectorStore ────────────────────────────────────────────────

clip_embeddings = CLIPEmbeddings()

vectorstore = LangchainQdrant(
    client=qdrant_client,
    collection_name=COLLECTION,
    embedding=clip_embeddings,
    content_payload_key="description",
    metadata_payload_key="metadata",
)


def retrieve_candidates_lc(query_vector: List[float], top_k: int = 5) -> List[Document]:
    return vectorstore.similarity_search_by_vector(query_vector, k=top_k)


def get_full_payload(doc: Document) -> dict:
    """
    Fetch the complete Qdrant payload for a document using its point ID.
    langchain-qdrant only surfaces _id and _collection_name in metadata —
    we retrieve the rest directly from Qdrant.
    """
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
    """Fetch full Qdrant payloads for all docs in parallel."""
    futures = {
        executor.submit(get_full_payload, doc): i
        for i, doc in enumerate(docs)
    }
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


# ── LangGraph @tool functions ──────────────────────────────────────────────────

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
    print(f"  [tool] search_birds_by_feature: '{feature_query}'")
    docs = vectorstore.similarity_search(feature_query, k=5)
    if not docs:
        return "No matching birds found for this feature query."
    # Enrich with full payloads so tool results have proper names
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
    print(f"  [tool] get_sightings_by_location: '{species_name}' near '{location_name}'")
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


# ── LangGraph agent ────────────────────────────────────────────────────────────

AGENT_TOOLS = [search_birds_by_feature, get_sightings_by_location]

llm = ChatAnthropic(model="claude-sonnet-4-6", max_tokens=2048)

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
    llm,
    AGENT_TOOLS,
    prompt=SYSTEM_PROMPT
)


# ── Structured output extraction ───────────────────────────────────────────────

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
            "key_features": {
                "type": "array",
                "items": {"type": "string"}
            },
            "why_others_unlikely": {"type": "string"},
            "additional_notes": {"type": "string"},
            "reasoning": {"type": "string"},
            "tools_used": {
                "type": "array",
                "items": {"type": "string"}
            }
        },
        "required": [
            "common_name", "scientific_name", "confidence",
            "is_in_candidates", "key_features", "reasoning"
        ]
    }
}


def extract_structured_identification(agent_output: str, tools_used: List[str]) -> dict:
    extraction_prompt = f"""Based on your investigation, extract the final bird identification.

Your investigation conclusion:
{agent_output}

Tools used during investigation:
{chr(10).join(tools_used) if tools_used else 'None — identified from initial candidates'}

Call submit_bird_identification with the structured result."""

    response = anthropic_client.messages.create(
        model="claude-sonnet-4-6",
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


def run_langgraph_agent(agent_input: str) -> tuple:
    print("\n── LangGraph agent starting ──")

    result = agent_graph.invoke({
        "messages": [{"role": "user", "content": agent_input}]
    })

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

    print(f"── LangGraph agent finished — {len(tools_used)} tool call(s) made ──\n")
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
    LangChain 1.3.x + LangGraph pipeline:
      1. get_combined_embedding()            — multi-modal CLIP embedding
      2. retrieve_candidates_lc()            — LangChain QdrantVectorStore retrieval
      3. enrich_docs_with_payload()          — fetch full payloads from Qdrant
      4. get_wikipedia_urls_parallel...()    — parallel URL fetch
      5. run_langgraph_agent()               — LangGraph ReAct agent loop
      6. extract_structured_identification() — final typed output

    Returns: (identification, payloads, urls)
             payloads is returned so the /identify route can build candidate_list
    """
    # Step 1 & 2: Embed + retrieve
    query_vector = get_combined_embedding(text, images)
    docs = retrieve_candidates_lc(query_vector, top_k=5)

    # Step 3: Fetch full payloads (langchain-qdrant only returns _id in metadata)
    payloads = enrich_docs_with_payload(docs)

    # Step 4: Wikipedia URLs + context
    urls = get_wikipedia_urls_parallel_from_payloads(payloads)
    context = build_context_from_payloads(payloads, urls)

    # Step 5: Build agent input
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
        + (f"\n\nNote: {len(images_b64)} image(s) were provided by the user." if has_images else "")
    )

    # Step 6: Run LangGraph agent
    agent_output, tools_used = run_langgraph_agent(agent_input)

    # Step 7: Extract structured result
    identification = extract_structured_identification(agent_output, tools_used)

    # Return payloads so the route can build the candidate list
    return identification, payloads, urls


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
        # payloads now returned from identify_bird_lc — no more NameError
        identification, payloads, urls = identify_bird_lc(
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
                "score": round(1.0 - (i * 0.05), 2),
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