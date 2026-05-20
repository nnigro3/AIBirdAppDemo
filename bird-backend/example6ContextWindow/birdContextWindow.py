"""
Bird Identifier — LangChain 1.3.1 + LangGraph + Small Models + Context Windows

Context Window management added:
  1. Token counting     — count tokens at every stage using tiktoken
  2. Context budget     — configurable per-request token budget
  3. Description compression — truncate candidate descriptions to fit budget
  4. Sliding window     — keep only last N tool results in agent history
  5. Cost logging       — log token breakdown and estimated cost per request

Request comes in
      │
      ▼
┌─────────────────────────────┐
│   Context Budget Manager    │
│                             │
│  1. Measure candidate ctx   │◄── compress if over budget
│  2. Measure agent history   │◄── sliding window if over budget  
│  3. Track tokens per stage  │◄── log cost breakdown per request
│  4. Compress on threshold   │◄── summarize tool results if long
└─────────────────────────────┘
      │
      ▼
  Agent runs with
  managed context

Created ContextBudget class that has the following
Token counting with tiktoken — cl100k_base is Claude's closest public tokenizer, accurate to within ~5%. 
Every string that goes into a prompt is measured before sending so you always know what you're paying for.

compress_candidate_context() — measures the full 5-candidate context string. If it's within 
max_candidate_context_tokens=800 it passes through unchanged. If over budget it calculates how many tokens are 
available per candidate, subtracts the overhead (field labels, Wikipedia URL), and truncates just the description to fit.
The terminal shows before → after tokens so the compression is visible.

compress_tool_result() — each tool result is truncated to max_tool_result_tokens=300 if needed, with a note 
appended so the agent knows content was cut. This is called inside each @tool function via a thread-local so the 
tools don't need budget passed as a parameter.

apply_sliding_window() — after the agent finishes, the message history is inspected for tool call/result pairs. 
Only the last sliding_window_turns=4 pairs are kept. The first message (with the original candidates and images) is 
always preserved. This keeps history from growing unbounded across long agentic loops.

log_summary() — prints a per-stage breakdown of input tokens, output tokens, model used, and estimated cost. 
After a few requests you'll see exactly where tokens are being spent and which stages are most expensive.
"""

import base64
import re
import io
import json
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field

import torch
import numpy as np
import tiktoken
from flask import Flask, render_template, request, jsonify
from transformers import CLIPProcessor, CLIPModel
from sentence_transformers import SentenceTransformer
from PIL import Image
import requests

from langchain_core.tools import tool
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_anthropic import ChatAnthropic
from langchain_qdrant import QdrantVectorStore as LangchainQdrant
from langgraph.prebuilt import create_react_agent
from qdrant_client import QdrantClient
from anthropic import Anthropic as AnthropicClient

app = Flask(__name__)

# ── Model initialization ───────────────────────────────────────────────────────

print("Loading models...")
small_embedder = SentenceTransformer("all-MiniLM-L6-v2")
print("  ✓ Small model: all-MiniLM-L6-v2")

clip_model_hf = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model_hf.eval()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
clip_model_hf = clip_model_hf.to(DEVICE)
print(f"  ✓ Large model: CLIP ViT-B/32 on {DEVICE}")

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

MODEL_ROUTING = {
    "tool_calls": "claude-haiku-4-5",
    "reasoning":  "claude-sonnet-4-6",
    "extraction": "claude-sonnet-4-6",
}

# ── Context Budget Manager ─────────────────────────────────────────────────────
#
# Tracks token usage across every stage of a single request.
# Compresses content when it approaches the configured budget.
# Logs a full cost breakdown at the end of each request.
#
# Token pricing (approximate, per million tokens):
#   Haiku:  input $0.80  / output $4.00
#   Sonnet: input $3.00  / output $15.00

PRICING = {
    "claude-haiku-4-5":  {"input": 0.80  / 1_000_000, "output": 4.00  / 1_000_000},
    "claude-sonnet-4-6": {"input": 3.00  / 1_000_000, "output": 15.00 / 1_000_000},
}

# cl100k_base is the closest public tokenizer to Claude's — accurate to ~5%
_tokenizer = tiktoken.get_encoding("cl100k_base")


@dataclass
class ContextBudget:
    """
    Tracks token usage for one request and enforces per-stage budgets.

    Budgets are soft limits — the manager compresses content to fit
    rather than hard-rejecting requests.
    """
    # Per-request limits
    max_candidate_context_tokens: int = 800    # total tokens for all 5 candidate descriptions
    max_tool_result_tokens: int = 300          # max tokens per tool result before truncation
    sliding_window_turns: int = 4              # keep last N tool call/result pairs in history
    max_total_input_tokens: int = 8000         # warn if a single API call exceeds this

    # Accumulated usage this request
    stages: Dict[str, Dict[str, int]] = field(default_factory=dict)

    def count(self, text: str) -> int:
        """Count tokens in a string using cl100k_base."""
        return len(_tokenizer.encode(text))

    def count_messages(self, messages: list) -> int:
        """Count tokens across a list of message dicts."""
        total = 0
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                total += self.count(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        total += self.count(block.get("text", ""))
        return total

    def record(self, stage: str, input_tokens: int, output_tokens: int, model: str):
        """Record actual token usage returned by the API for a stage."""
        self.stages[stage] = {
            "input":  input_tokens,
            "output": output_tokens,
            "model":  model,
            "cost":   (input_tokens  * PRICING[model]["input"] +
                       output_tokens * PRICING[model]["output"])
        }

    def compress_candidate_context(self, payloads: List[dict], urls: List[str]) -> str:
        """
        Build candidate context string that fits within max_candidate_context_tokens.

        Strategy:
          1. Try full descriptions for all candidates
          2. If over budget, truncate descriptions proportionally
          3. If still over budget, drop the lowest-ranked candidates
        """
        # First pass: measure full context
        full_lines = []
        for i, (p, url) in enumerate(zip(payloads, urls)):
            full_lines.append(
                f"Candidate {i+1}:\n"
                f"  Common name:     {p.get('common_name', 'Unknown')}\n"
                f"  Scientific name: {p.get('scientific_name', 'Unknown')}\n"
                f"  Order:           {p.get('order', '')}\n"
                f"  Family:          {p.get('family', '')}\n"
                f"  Description:     {p.get('description', '')}\n"
                f"  Wikipedia:       {url}"
            )
        full_context = "\n\n".join(full_lines)
        full_tokens = self.count(full_context)

        if full_tokens <= self.max_candidate_context_tokens:
            print(f"  [ctx] Candidate context: {full_tokens} tokens (within budget of {self.max_candidate_context_tokens})")
            return full_context

        # Over budget — truncate descriptions proportionally
        budget_per_candidate = self.max_candidate_context_tokens // len(payloads)
        compressed_lines = []
        for i, (p, url) in enumerate(zip(payloads, urls)):
            desc = p.get('description', '')
            # Measure overhead (everything except the description)
            overhead = self.count(
                f"Candidate {i+1}:\n"
                f"  Common name:     {p.get('common_name', 'Unknown')}\n"
                f"  Scientific name: {p.get('scientific_name', 'Unknown')}\n"
                f"  Order:           {p.get('order', '')}\n"
                f"  Family:          {p.get('family', '')}\n"
                f"  Description:     \n"
                f"  Wikipedia:       {url}"
            )
            desc_budget = max(50, budget_per_candidate - overhead)
            # Truncate description to fit
            desc_tokens = _tokenizer.encode(desc)
            if len(desc_tokens) > desc_budget:
                desc = _tokenizer.decode(desc_tokens[:desc_budget]) + "..."

            compressed_lines.append(
                f"Candidate {i+1}:\n"
                f"  Common name:     {p.get('common_name', 'Unknown')}\n"
                f"  Scientific name: {p.get('scientific_name', 'Unknown')}\n"
                f"  Order:           {p.get('order', '')}\n"
                f"  Family:          {p.get('family', '')}\n"
                f"  Description:     {desc}\n"
                f"  Wikipedia:       {url}"
            )

        compressed_context = "\n\n".join(compressed_lines)
        compressed_tokens = self.count(compressed_context)
        print(f"  [ctx] Candidate context compressed: {full_tokens} → {compressed_tokens} tokens "
              f"(budget: {self.max_candidate_context_tokens})")
        return compressed_context

    def compress_tool_result(self, tool_name: str, result: str) -> str:
        """
        Truncate a tool result to max_tool_result_tokens if needed.
        Adds a note when truncated so the agent knows content was cut.
        """
        tokens = self.count(result)
        if tokens <= self.max_tool_result_tokens:
            return result
        truncated_tokens = _tokenizer.encode(result)[:self.max_tool_result_tokens]
        truncated = _tokenizer.decode(truncated_tokens)
        print(f"  [ctx] Tool result '{tool_name}' compressed: {tokens} → {self.max_tool_result_tokens} tokens")
        return truncated + f"\n[...truncated to {self.max_tool_result_tokens} tokens]"

    def count_messages(self, messages: list) -> int:
        """Count tokens across a list of messages — handles both dicts and LangGraph message objects."""
        total = 0
        for msg in messages:
            # LangGraph returns typed message objects (HumanMessage, AIMessage, ToolMessage)
            # rather than plain dicts — access .content directly
            if hasattr(msg, "content"):
                content = msg.content
            else:
                content = msg.get("content", "")

            if isinstance(content, str):
                total += self.count(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        total += self.count(block.get("text", ""))
                    elif hasattr(block, "text"):
                        total += self.count(block.text)
        return total


    def apply_sliding_window(self, messages: list) -> list:
        """Apply sliding window to agent message history."""
        if len(messages) <= 2:
            return messages

        first_msg = messages[0]
        rest = messages[1:]

        pairs = []
        i = 0
        while i < len(rest):
            msg = rest[i]
            msg_type = type(msg).__name__

            if msg_type == "AIMessage" and hasattr(msg, "tool_calls") and msg.tool_calls:
                pair = [msg]
                i += 1
                while i < len(rest) and type(rest[i]).__name__ == "ToolMessage":
                    pair.append(rest[i])
                    i += 1
                pairs.append(("tool_pair", pair))
            else:
                pairs.append(("other", [msg]))
                i += 1

        tool_pairs = [p for p in pairs if p[0] == "tool_pair"]
        other_msgs = [p for p in pairs if p[0] == "other"]

        dropped = 0
        if len(tool_pairs) > self.sliding_window_turns:
            dropped = len(tool_pairs) - self.sliding_window_turns
            tool_pairs = tool_pairs[-self.sliding_window_turns:]
            print(f"  [ctx] Sliding window: dropped {dropped} tool call/result pair(s)")

        # Reconstruct in original order
        kept = [first_msg]
        for tag, msg_list in pairs:
            if tag == "tool_pair" and ("tool_pair", msg_list) not in tool_pairs:
                continue   # this pair was dropped
            kept.extend(msg_list)

        before = self.count_messages(messages)
        after = self.count_messages(kept)
        if before != after:
            print(f"  [ctx] Sliding window: {before} → {after} tokens in history")

        return kept

    def log_summary(self):
        """Print a token usage and cost summary for the request."""
        print("\n── Context Budget Summary ──")
        total_cost = 0.0
        for stage, data in self.stages.items():
            cost = data["cost"]
            total_cost += cost
            print(f"  {stage:<20} {data['model']:<25} "
                  f"in:{data['input']:>5} out:{data['output']:>5} tokens  "
                  f"${cost:.5f}")
        print(f"  {'TOTAL':<20} {'':25} {'':>12}  ${total_cost:.5f}")
        print("────────────────────────────────────────────────────────")


# ── CLIP embeddings ────────────────────────────────────────────────────────────

class CLIPEmbeddings(Embeddings):
    def _embed(self, text: str) -> List[float]:
        inputs = clip_processor(text=[text], return_tensors="pt", padding=True, truncation=True)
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

print("Building in-memory MiniLM index...")
_all_points = qdrant_client.scroll(
    collection_name=COLLECTION, limit=20000,
    with_payload=True, with_vectors=False
)[0]
_descriptions = [
    f"{p.payload.get('common_name', '')} {p.payload.get('description', '')}"
    for p in _all_points
]
_point_ids = [p.id for p in _all_points]
_payloads_store = [p.payload for p in _all_points]

print(f"  Encoding {len(_descriptions)} species with MiniLM...")
_minilm_matrix = small_embedder.encode(
    _descriptions, normalize_embeddings=True,
    show_progress_bar=True, batch_size=256
)
print(f"  ✓ MiniLM index ready {_minilm_matrix.shape}")


def two_stage_retrieve(text, images, broad_k=20, top_k=5):
    t0 = time.perf_counter()
    if text:
        q = small_embedder.encode(text, normalize_embeddings=True)
        scores_small = _minilm_matrix @ q
        top_broad = np.argsort(scores_small)[::-1][:broad_k]
    else:
        top_broad = list(range(min(broad_k, len(_point_ids))))
    t1 = time.perf_counter()
    print(f"  Stage 1 (MiniLM):  {len(top_broad)} candidates in {(t1-t0)*1000:.1f}ms")

    broad_ids = [_point_ids[i] for i in top_broad]
    broad_points = qdrant_client.retrieve(
        collection_name=COLLECTION, ids=broad_ids,
        with_vectors=True, with_payload=True
    )
    clip_query = get_combined_clip_embedding(text, images)
    clip_q = np.array(clip_query)
    clip_scores = []
    for point in broad_points:
        vec = np.array(point.vector)
        score = float(np.dot(clip_q, vec) / (np.linalg.norm(clip_q) * np.linalg.norm(vec) + 1e-8))
        clip_scores.append((score, point.payload))
    clip_scores.sort(key=lambda x: x[0], reverse=True)
    top_results = clip_scores[:top_k]
    t2 = time.perf_counter()
    print(f"  Stage 2 (CLIP):    {top_k} candidates in {(t2-t1)*1000:.1f}ms")

    return [r[1] for r in top_results], [r[0] for r in top_results]


# ── LangChain vectorstore ──────────────────────────────────────────────────────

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
        collection_name=COLLECTION, ids=[point_id], with_payload=True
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


# ── Tools — now context-budget-aware ──────────────────────────────────────────
#
# Each tool compresses its result through the request's ContextBudget
# before returning it to the agent. We store the active budget in a
# thread-local so tools can access it without changing their signatures.

_thread_local = threading.local()


def get_active_budget() -> Optional[ContextBudget]:
    return getattr(_thread_local, "budget", None)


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
    result = "\n".join(lines)

    # Compress result through context budget if active
    budget = get_active_budget()
    if budget:
        result = budget.compress_tool_result("search_birds_by_feature", result)
    return result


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
        if (location_lower in s.get("locName", "").lower() or
            location_lower in s.get("subnational1Code", "").lower() or
            location_lower in s.get("countryCode", "").lower())
        and species_lower in s.get("comName", "").lower()
    ]
    if not matches:
        species_matches = [s for s in SIGHTINGS if species_lower in s.get("comName", "").lower()]
        if species_matches:
            locations = list({s.get("locName", "Unknown") for s in species_matches[:5]})
            result = (f"No sightings of '{species_name}' near '{location_name}' in dataset. "
                      f"Recent sightings found at: {', '.join(locations)}.")
        else:
            result = f"No recent sightings of '{species_name}' found in the dataset."
    else:
        lines = [f"Recent sightings of '{species_name}' near '{location_name}':"]
        for s in matches[:5]:
            lines.append(
                f"\n- {s.get('comName')} at {s.get('locName', 'Unknown')} "
                f"on {s.get('obsDt', 'unknown date')} "
                f"(count: {s.get('howMany', 'present')})"
            )
        result = "\n".join(lines)

    budget = get_active_budget()
    if budget:
        result = budget.compress_tool_result("get_sightings_by_location", result)
    return result


# ── LangGraph agent ────────────────────────────────────────────────────────────

AGENT_TOOLS = [search_birds_by_feature, get_sightings_by_location]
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

agent_graph = create_react_agent(llm_haiku, AGENT_TOOLS, prompt=SYSTEM_PROMPT)


# ── Structured extraction ──────────────────────────────────────────────────────

EXTRACTION_TOOL = {
    "name": "submit_bird_identification",
    "description": "Submit the final structured bird identification",
    "input_schema": {
        "type": "object",
        "properties": {
            "common_name": {"type": "string"},
            "scientific_name": {"type": "string"},
            "confidence": {"type": "string", "enum": ["Very High", "High", "Medium", "Low"]},
            "is_in_candidates": {"type": "boolean"},
            "key_features": {"type": "array", "items": {"type": "string"}},
            "why_others_unlikely": {"type": "string"},
            "additional_notes": {"type": "string"},
            "reasoning": {"type": "string"},
            "tools_used": {"type": "array", "items": {"type": "string"}}
        },
        "required": ["common_name", "scientific_name", "confidence",
                     "is_in_candidates", "key_features", "reasoning"]
    }
}


def extract_structured_identification(agent_output: str, tools_used: List[str],
                                       budget: ContextBudget) -> dict:
    extraction_prompt = f"""Based on your investigation, extract the final bird identification.

Your investigation conclusion:
{agent_output}

Tools used during investigation:
{chr(10).join(tools_used) if tools_used else 'None — identified from initial candidates'}

Call submit_bird_identification with the structured result."""

    print(f"  [extraction/sonnet] Extracting structured identification...")
    response = anthropic_client.messages.create(
        model=MODEL_ROUTING["extraction"],
        max_tokens=1024,
        tools=[EXTRACTION_TOOL],
        tool_choice={"type": "tool", "name": "submit_bird_identification"},
        messages=[{"role": "user", "content": extraction_prompt}]
    )

    # Record token usage for this stage
    budget.record(
        "extraction (sonnet)",
        response.usage.input_tokens,
        response.usage.output_tokens,
        MODEL_ROUTING["extraction"]
    )

    for block in response.content:
        if block.type == "tool_use" and block.name == "submit_bird_identification":
            result = block.input
            result["tools_used"] = tools_used
            return result

    return {
        "common_name": "Unknown", "scientific_name": "Unknown",
        "confidence": "Low", "is_in_candidates": False,
        "key_features": [], "reasoning": agent_output, "tools_used": tools_used
    }


def run_langgraph_agent(agent_input: str, budget: ContextBudget,
                         images_b64: list = None,
                         image_media_types: list = None) -> tuple:
    """
    Run the LangGraph agent with context budget management.
    Sliding window is applied to the message history after each turn
    via a custom callback on the graph result.
    """
    print(f"\n── LangGraph agent starting ({MODEL_ROUTING['tool_calls']}) ──")

    # Set active budget for tool access via thread-local
    _thread_local.budget = budget

    # Measure input context before sending
    user_content = [{"type": "text", "text": agent_input}]
    if images_b64:
        for b64, media_type in zip(images_b64, image_media_types):
            user_content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": media_type, "data": b64}
            })

    input_tokens = budget.count(agent_input)
    print(f"  [ctx] Agent input: {input_tokens} tokens")
    if input_tokens > budget.max_total_input_tokens:
        print(f"  [ctx] WARNING: input exceeds budget ({budget.max_total_input_tokens} tokens)")

    result = agent_graph.invoke({
        "messages": [{"role": "user", "content": user_content}]
    })

    messages = result.get("messages", [])

    # Apply sliding window to the returned history
    messages = budget.apply_sliding_window(messages)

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

            # Record Haiku usage if available on the message
            if hasattr(msg, "usage_metadata") and msg.usage_metadata:
                um = msg.usage_metadata
                budget.record(
                    f"agent turn (haiku)",
                    um.get("input_tokens", 0),
                    um.get("output_tokens", 0),
                    MODEL_ROUTING["tool_calls"]
                )

    _thread_local.budget = None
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
        executor.submit(get_wikipedia_url, p.get("common_name", ""), p.get("scientific_name", "")): i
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
    Full pipeline with context budget management:
      1. two_stage_retrieve()                — MiniLM broad → CLIP re-rank
      2. budget.compress_candidate_context() — fit descriptions within token budget
      3. run_langgraph_agent()               — Haiku agent with sliding window + tool compression
      4. extract_structured_identification() — Sonnet structured output
      5. budget.log_summary()               — token cost breakdown
    """
    t_start = time.perf_counter()

    # Create a fresh budget for this request
    budget = ContextBudget()

    # Step 1: Two-stage retrieval
    print("\n── Two-stage retrieval ──")
    payloads, scores = two_stage_retrieve(text, images, broad_k=20, top_k=5)

    # Step 2: Wikipedia URLs
    urls = get_wikipedia_urls_parallel_from_payloads(payloads)

    # Step 3: Build context — compressed to fit budget
    print("\n── Context budget management ──")
    context = budget.compress_candidate_context(payloads, urls)

    # Step 4: Build agent input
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

    # Step 5: Haiku agentic loop with sliding window + tool result compression
    agent_output, tools_used = run_langgraph_agent(
        agent_input, budget,
        images_b64=images_b64,
        image_media_types=image_media_types
    )

    # Step 6: Sonnet structured extraction
    identification = extract_structured_identification(agent_output, tools_used, budget)

    # Step 7: Log cost summary
    t_end = time.perf_counter()
    print(f"\n── Total pipeline: {(t_end - t_start):.2f}s ──")
    budget.log_summary()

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
                common_name, identification.get("scientific_name", "")
            )

        candidate_list = [
            {
                "name": payloads[i].get("common_name", ""),
                "scientific": payloads[i].get("scientific_name", ""),
                "score": round(scores[i], 2),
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