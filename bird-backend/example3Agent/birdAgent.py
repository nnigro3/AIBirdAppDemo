import base64
import re
import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
from flask import Flask, render_template, request, jsonify
from transformers import CLIPProcessor, CLIPModel
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchText
from anthropic import Anthropic
from PIL import Image
import requests
""""
This example updates our apt to use agent with an act observer respond loop

It adds the following tools for the agent flow

search_birds_by_feature — queries Qdrant with a specific feature description
get_sightings_by_location — queries the eBird sightings data you already have
submit_bird_identification — the existing tool from function schemas, now the loop's

The angent flow is as follows:

User submits photo / text of a duck
         │
Turn 1 — PLAN + ACT
Claude calls: search_by_feature("webbed feet waterfowl")
         │
         ▼
Turn 1 — OBSERVE
Qdrant returns: Mallard, Pintail, Teal...
         │
         ▼
Turn 2 — REFLECT + ACT
Claude thinks: "I need range data to narrow this down"
Claude calls: get_sightings_by_location(lat=40.7, lon=-74.0)
         │
         ▼
Turn 2 — OBSERVE
eBird returns: Mallard common here in winter, Pintail rare
         │
         ▼
Turn 3 — SUBMIT
Claude calls: submit_bird_identification(...)
         │
         ▼
Final structured result returned to user

Here's how each part of the agentic loop maps to the Plan → Act → Observe → Reflect pattern:

PLAN — the system prompt gives Claude an explicit investigation strategy: check confidence first, 
use tools only when uncertain, cap at 2-3 calls before submitting. This shapes Claude's reasoning 
before it takes any action.

ACT — Claude calls one of three tools. search_birds_by_feature re-queries Qdrant with a specific trait 
(e.g. "long curved orange bill wading bird") rather than the original query. get_sightings_by_location checks your 
eBird sightings JSON to verify whether a candidate species actually appears in the user's area. 
submit_bird_identification is the exit action.

OBSERVE — each tool result is appended to the message history as a tool_result content block. 
Claude sees the output of its own actions before deciding what to do next.

REFLECT — on each subsequent turn Claude receives the full conversation history including all previous tool calls 
and results. It decides whether it has enough evidence to submit or needs another investigation step.

Exit condition — the loop terminates the moment Claude calls submit_bird_identification. 
If it hits max_turns=6 without submitting, a final forced call with 
tool_choice={"type": "tool", "name": "submit_bird_identification"} gets the best available answer.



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

# Load sightings data once at startup for location queries
try:
    with open("../ebird_sightings.json") as f:
        SIGHTINGS = json.load(f)
    print(f"Loaded {len(SIGHTINGS)} eBird sightings")
except FileNotFoundError:
    SIGHTINGS = []
    print("Warning: ebird_sightings.json not found — location tool will return empty results")


# ── Tool schemas ───────────────────────────────────────────────────────────────
#
# Claude has three tools available in the agentic loop:
#
#   1. search_birds_by_feature  — ACT: query Qdrant with a feature description
#   2. get_sightings_by_location — ACT: check eBird data for a location
#   3. submit_bird_identification — EXIT: structured final answer
#
# The loop continues until Claude calls submit_bird_identification.

TOOLS = [
    {
        "name": "search_birds_by_feature",
        "description": (
            "Search the bird database for species matching a specific visual or "
            "behavioral feature. Use this to narrow candidates when the initial "
            "results are uncertain or when you want to verify a specific trait. "
            "Returns up to 5 matching species with descriptions."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "feature_query": {
                    "type": "string",
                    "description": (
                        "A natural language description of the feature to search for, "
                        "e.g. 'bright red crest on small bird', 'long curved bill wading bird', "
                        "'black and white striped wings'"
                    )
                },
                "reason": {
                    "type": "string",
                    "description": "Why you are searching for this feature — what you are trying to confirm or rule out"
                }
            },
            "required": ["feature_query", "reason"]
        }
    },
    {
        "name": "get_sightings_by_location",
        "description": (
            "Look up recent bird sightings near a geographic location using eBird data. "
            "Use this to check whether a candidate species is actually present in the "
            "area where the bird was observed. Helps rule out species that are out of range."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "location_name": {
                    "type": "string",
                    "description": "Name of the location, e.g. 'New York', 'Florida Everglades', 'Pacific Northwest'"
                },
                "species_name": {
                    "type": "string",
                    "description": "Common name of the species to check for, e.g. 'American Robin'"
                },
                "reason": {
                    "type": "string",
                    "description": "Why you are checking this location — what you are trying to confirm or rule out"
                }
            },
            "required": ["location_name", "species_name", "reason"]
        }
    },
    {
        "name": "submit_bird_identification",
        "description": (
            "Submit the final bird identification. Call this when you have gathered "
            "enough evidence to make a confident identification. This ends the "
            "investigation loop."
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
                    "description": "Scientific name, e.g. 'Turdus migratorius'"
                },
                "confidence": {
                    "type": "string",
                    "enum": ["Very High", "High", "Medium", "Low"],
                    "description": "Confidence level of the identification"
                },
                "is_in_candidates": {
                    "type": "boolean",
                    "description": "True if the identified bird was in the initial Qdrant candidates"
                },
                "key_features": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Visual or behavioral features that support this identification"
                },
                "why_others_unlikely": {
                    "type": "string",
                    "description": "Why the other candidate species are less likely"
                },
                "additional_notes": {
                    "type": "string",
                    "description": "Extra context — habitat, range, behavior, seasonal notes"
                },
                "reasoning": {
                    "type": "string",
                    "description": "Full step-by-step reasoning including what tools were used and what they revealed"
                },
                "tools_used": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of tool calls made during investigation, e.g. ['search_birds_by_feature: red crest', 'get_sightings_by_location: New York']"
                }
            },
            "required": [
                "common_name", "scientific_name", "confidence",
                "is_in_candidates", "key_features", "reasoning"
            ]
        }
    }
]


# ── Tool implementations ───────────────────────────────────────────────────────

def tool_search_birds_by_feature(feature_query: str, reason: str) -> str:
    """
    ACT: Embed the feature query and search Qdrant for matching birds.
    Returns a formatted string of up to 5 results for Claude to OBSERVE.
    """
    print(f"  [tool] search_birds_by_feature: '{feature_query}' — {reason}")

    inputs = clip_processor(
        text=[feature_query], return_tensors="pt", padding=True, truncation=True
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        features = clip_model.get_text_features(**inputs)
    if hasattr(features, 'pooler_output'):
        features = features.pooler_output
    features = features / features.norm(dim=-1, keepdim=True)
    vector = features[0].cpu().numpy().tolist()

    results = qdrant.query_points(
        collection_name=COLLECTION,
        query=vector,
        limit=5
    ).points

    if not results:
        return "No matching birds found for this feature query."

    lines = [f"Search results for '{feature_query}':"]
    for r in results:
        p = r.payload
        lines.append(
            f"\n- {p['common_name']} ({p['scientific_name']}) "
            f"[similarity: {r.score:.2f}]\n"
            f"  {p['description'][:150]}..."
        )
    return "\n".join(lines)


def tool_get_sightings_by_location(location_name: str, species_name: str, reason: str) -> str:
    """
    ACT: Search the loaded eBird sightings for a species near a location.
    Returns a formatted string of recent sightings for Claude to OBSERVE.
    """
    print(f"  [tool] get_sightings_by_location: '{species_name}' near '{location_name}' — {reason}")

    if not SIGHTINGS:
        return "Sightings data not available."

    location_lower = location_name.lower()
    species_lower = species_name.lower()

    # Match on location name in the observation's location field
    # and species name in the common name field
    matches = [
        s for s in SIGHTINGS
        if (
            location_lower in s.get("locName", "").lower() or
            location_lower in s.get("subnational1Code", "").lower() or
            location_lower in s.get("countryCode", "").lower()
        ) and species_lower in s.get("comName", "").lower()
    ]

    if not matches:
        # Broaden to just species if no location match
        species_matches = [
            s for s in SIGHTINGS
            if species_lower in s.get("comName", "").lower()
        ]
        if species_matches:
            locations = list({s.get("locName", "Unknown") for s in species_matches[:5]})
            return (
                f"No sightings of '{species_name}' found near '{location_name}' "
                f"in the current dataset. However, recent sightings of this species "
                f"were found at: {', '.join(locations)}."
            )
        return f"No recent sightings of '{species_name}' found in the dataset."

    lines = [f"Recent sightings of '{species_name}' near '{location_name}':"]
    for s in matches[:5]:
        lines.append(
            f"\n- {s.get('comName')} at {s.get('locName', 'Unknown location')} "
            f"on {s.get('obsDt', 'unknown date')} "
            f"(count: {s.get('howMany', 'present')})"
        )
    return "\n".join(lines)


def dispatch_tool(tool_name: str, tool_input: dict) -> str:
    """Route a tool call from Claude to the correct implementation."""
    if tool_name == "search_birds_by_feature":
        return tool_search_birds_by_feature(
            tool_input["feature_query"],
            tool_input.get("reason", "")
        )
    elif tool_name == "get_sightings_by_location":
        return tool_get_sightings_by_location(
            tool_input["location_name"],
            tool_input["species_name"],
            tool_input.get("reason", "")
        )
    else:
        return f"Unknown tool: {tool_name}"


# ── Agentic loop ───────────────────────────────────────────────────────────────

def run_agentic_loop(messages: list, max_turns: int = 6) -> dict:
    """
    Plan → Act → Observe → Reflect loop.

    Each turn:
      1. Claude receives the current message history (PLAN / REFLECT)
      2. Claude calls one or more tools (ACT)
      3. Tool results are appended to the history (OBSERVE)
      4. Loop continues until Claude calls submit_bird_identification or max_turns reached

    Returns the final identification dict from submit_bird_identification.
    """
    turn = 0

    while turn < max_turns:
        turn += 1
        print(f"\n── Agentic loop turn {turn}/{max_turns} ──")

        response = claude.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=2048,
            tools=TOOLS,
            messages=messages
        )

        print(f"  stop_reason: {response.stop_reason}")

        # Append Claude's response to the conversation history
        messages.append({"role": "assistant", "content": response.content})

        # Check each content block Claude returned
        tool_results = []
        final_identification = None

        for block in response.content:
            if block.type == "tool_use":
                print(f"  Claude calls: {block.name}({json.dumps(block.input)[:120]})")

                if block.name == "submit_bird_identification":
                    # EXIT CONDITION — Claude is done investigating
                    final_identification = block.input
                    print(f"  ✓ Identification submitted: {block.input.get('common_name')} ({block.input.get('confidence')})")
                else:
                    # ACT — run the tool and collect the result
                    result_text = dispatch_tool(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result_text
                    })

        # If Claude submitted its final answer, we're done
        if final_identification:
            return final_identification

        # If Claude made tool calls (but not submit), append results and loop
        if tool_results:
            messages.append({"role": "user", "content": tool_results})
        elif response.stop_reason == "end_turn":
            # Claude stopped without calling any tool — extract from text if possible
            print("  Warning: Claude stopped without calling submit_bird_identification")
            for block in response.content:
                if hasattr(block, "text"):
                    return {
                        "common_name": "Unknown",
                        "scientific_name": "Unknown",
                        "confidence": "Low",
                        "is_in_candidates": False,
                        "key_features": [],
                        "reasoning": block.text,
                        "why_others_unlikely": "",
                        "additional_notes": "",
                        "tools_used": []
                    }

    # Max turns reached — ask Claude to submit what it has
    print("  Max turns reached — forcing submission")
    messages.append({
        "role": "user",
        "content": [{
            "type": "text",
            "text": "You have reached the maximum number of investigation turns. "
                    "Please call submit_bird_identification now with your best assessment "
                    "based on the evidence gathered so far."
        }]
    })

    response = claude.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        tools=TOOLS,
        tool_choice={"type": "tool", "name": "submit_bird_identification"},
        messages=messages
    )

    for block in response.content:
        if block.type == "tool_use" and block.name == "submit_bird_identification":
            return block.input

    return {
        "common_name": "Unknown",
        "scientific_name": "Unknown",
        "confidence": "Low",
        "is_in_candidates": False,
        "key_features": [],
        "reasoning": "Max investigation turns reached without a confident identification.",
        "tools_used": []
    }


# ── Wikipedia utilities ────────────────────────────────────────────────────────

def name_to_wikipedia_url(name: str) -> str:
    name = re.sub(r'\(.*?\)', '', name).strip().replace("*", "").strip()
    slug = "_".join(word.capitalize() for word in name.split())
    return f"https://en.wikipedia.org/wiki/{slug}"


def get_wikipedia_url(common_name: str, scientific_name: str) -> str:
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


# ── Result formatter ───────────────────────────────────────────────────────────

def format_identification(identification: dict) -> str:
    """Convert the structured tool result to markdown for the frontend."""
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
        lines += ["", "**6. Tools Used**"]
        for t in tools_used:
            lines.append(f"- {t}")

    return "\n".join(lines)


# ── Main RAG + agentic pipeline ────────────────────────────────────────────────

def identify_bird_rag(text=None, images=None, images_b64=None, image_media_types=None):
    """
    Full pipeline:
      1. Embed query + retrieve initial candidates from Qdrant
      2. Fetch Wikipedia URLs in parallel
      3. Build initial prompt with candidates as context
      4. Run agentic loop (Plan → Act → Observe → Reflect → Submit)
      5. Return structured identification + candidate metadata
    """
    # Step 1: Initial retrieval
    candidates = retrieve_candidates(text=text, images=images)
    urls = get_wikipedia_urls_parallel(candidates)
    context = build_context(candidates, urls)

    has_images = bool(images_b64)
    if has_images and text:
        basis = "the images provided and the user's description,"
    elif has_images:
        basis = "the images provided,"
    else:
        basis = "the user's description,"

    query_description = f'The user described the bird as: "{text}"\n\n' if text else ""

    # Step 2: Build the initial prompt — this is the PLAN phase
    system_prompt = """You are an expert ornithologist with access to a bird database and \
recent sighting records. Your job is to identify birds by investigating the evidence \
systematically before committing to a final answer.

Investigation strategy:
- Start by reviewing the initial candidates from the database
- If you are confident (>80%) based on the initial candidates and any image/description, \
submit your answer immediately
- If uncertain, use search_birds_by_feature to query the database for specific traits \
you want to verify
- Use get_sightings_by_location if the user mentioned a location and you want to check \
whether a candidate species is present there
- Use at most 2-3 tool calls before submitting — don't over-investigate
- Always end by calling submit_bird_identification with your final answer"""

    user_content = [
        {
            "type": "text",
            "text": f"""{query_description}Here are the initial candidate species \
retrieved from the bird database based on {basis}:

{context}

Investigate these candidates and identify the most likely species. \
Use the available tools if you need more information, then call \
submit_bird_identification with your final answer."""
        }
    ]

    # Append images to the first user message
    if images_b64:
        for b64, media_type in zip(images_b64, image_media_types):
            user_content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": media_type, "data": b64}
            })

    # Step 3: Run the agentic loop
    messages = [{"role": "user", "content": user_content}]

    # Note: system prompt passed separately, not in messages
    # We patch it in by prepending to the first message for simplicity,
    # or pass via the system parameter
    identification = run_agentic_loop_with_system(messages, system_prompt)

    return identification, candidates, urls


def run_agentic_loop_with_system(messages: list, system: str, max_turns: int = 6) -> dict:
    """
    Agentic loop with a system prompt.
    Identical to run_agentic_loop but passes system separately to the API.
    """
    turn = 0

    while turn < max_turns:
        turn += 1
        print(f"\n── Agentic loop turn {turn}/{max_turns} ──")

        response = claude.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=2048,
            system=system,
            tools=TOOLS,
            messages=messages
        )

        print(f"  stop_reason: {response.stop_reason}")
        messages.append({"role": "assistant", "content": response.content})

        tool_results = []
        final_identification = None

        for block in response.content:
            if block.type == "tool_use":
                print(f"  Claude calls: {block.name}({json.dumps(block.input)[:120]})")

                if block.name == "submit_bird_identification":
                    final_identification = block.input
                    print(f"  ✓ {block.input.get('common_name')} ({block.input.get('confidence')})")
                else:
                    result_text = dispatch_tool(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result_text
                    })

        if final_identification:
            return final_identification

        if tool_results:
            messages.append({"role": "user", "content": tool_results})
        elif response.stop_reason == "end_turn":
            print("  Warning: Claude stopped without submitting")
            for block in response.content:
                if hasattr(block, "text"):
                    return {
                        "common_name": "Unknown",
                        "scientific_name": "Unknown",
                        "confidence": "Low",
                        "is_in_candidates": False,
                        "key_features": [],
                        "reasoning": block.text,
                        "why_others_unlikely": "",
                        "additional_notes": "",
                        "tools_used": []
                    }

    # Force submission at max turns
    print("  Max turns reached — forcing submission")
    messages.append({
        "role": "user",
        "content": [{
            "type": "text",
            "text": "Maximum investigation turns reached. Call submit_bird_identification now."
        }]
    })

    response = claude.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system=system,
        tools=TOOLS,
        tool_choice={"type": "tool", "name": "submit_bird_identification"},
        messages=messages
    )

    for block in response.content:
        if block.type == "tool_use" and block.name == "submit_bird_identification":
            return block.input

    return {
        "common_name": "Unknown",
        "scientific_name": "Unknown",
        "confidence": "Low",
        "is_in_candidates": False,
        "key_features": [],
        "reasoning": "Max turns reached without identification.",
        "tools_used": []
    }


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

        # Resolve top match Wikipedia URL
        common_name = identification.get("common_name", "")
        top_match_url = None

        if identification.get("is_in_candidates"):
            for i, c in enumerate(candidates):
                if (common_name.lower() in c.payload["common_name"].lower() or
                        c.payload["common_name"].lower() in common_name.lower()):
                    top_match_url = urls[i]
                    break

        if not top_match_url:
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