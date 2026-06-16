# Quick Run
docker run -p 6333:6333 qdrant/qdrant
python birAppComplete.py
cd bird-frontend
npm run dev

# birdAppDemo

A collection of examples referenced in the **JG AI Practitioner Study Guide**. Each example demonstrates a core AI concept with working code, explanations, and real-world use cases.

---

## AI Concepts Covered

| Code | Concept | What You'll Build |
|------|---------|-------------------|
| `Fc` | Function Calling | Implement tool use and API integration with LLMs. Design function schemas, handle responses, and manage errors. |
| `Vx` | Vector Databases | Set up and query vector databases. Understand indexing, similarity metrics, and performance tradeoffs. |
| `Rg` | RAG (Advanced) | Build complete RAG pipelines. Implement chunking strategies, retrieval optimization, and context management. |
| `Mm` | Multi-modal | Work with vision and audio models. Understand input processing, use cases, and limitations. |
| `Ag` | Agents | Implement basic agentic loops. Understand planning, tool selection, observation, and termination conditions. |
| `Fw` | Frameworks | Gain proficiency in at least one major AI framework. Understand abstractions, patterns, and when to use them. |
| `Sm` | Small Models | Know when and how to use smaller models. Understand cost/latency/quality tradeoffs. |
| `Cw` | Context Windows | Implement context management strategies. Handle sliding windows, compression, and chunking. Optimize for cost/quality tradeoffs. |

---

## Project Structure

```
birdAppDemo/
├── bird-backend/     # Python Flask API with AI concept examples
├── bird-database/    # (Optional) Data ingestion and vectorization scripts
└── bird-frontend/    # React JS frontend UI
```

---

## bird-backend

The backend contains a Flask server with working examples of each AI concept, using bird data as the domain.

### Examples included

| # | Topic | Concepts |
|---|-------|----------|
| 1 | RAG | Retrieval-Augmented Generation, multi-modal, vector databases |
| 2 | Function Calling | Tool use, API integration |
| 3 | Agent | Agentic loops, planning, tool selection |
| 4 | Framework | LangChain |
| 5 | Small Models | Cost/latency/quality tradeoffs |
| 6 | Context Window | Context management strategies |

### Setup

**1. Install Python dependencies**

```bash
pip install -r requirements.txt
```

**2. Set up Qdrant**

Follow the [Qdrant documentation](https://qdrant.tech/documentation/) to run a local instance.

**3. Load bird data into Qdrant**

```bash
cd bird-backend/setup
python loadQdrantWithBirdData.py
```

**4. Run an example**

Each example starts a Flask server on port `5000`, which the frontend connects to.

```bash
cd bird-backend
python example_<N>.py
```

---

## bird-database

> **Optional** — running `loadQdrantWithBirdData.py` from `bird-backend/setup` achieves the same result.

The database project demonstrates how to vectorize raw data for use in a RAG pipeline:

1. Fetches bird data from **eBird** and **Wikipedia**
2. Converts the data to **CLIP embeddings**
3. Stores embeddings in a **Qdrant** vector database

This is a practical example of the full data preparation step before retrieval-augmented generation.

---

## bird-frontend

A React JS application that provides the UI for interacting with the backend examples.

### Setup

```bash
cd bird-frontend
npm install
npm run dev
```

The app will connect to the Flask backend running on `http://localhost:5000`.

---

## Notes

- Each backend example is self-contained — run only the one you want to explore
- Spelling note: the study guide references "CLIP embeddings" (Contrastive Language–Image Pretraining), not "cip"
- Make sure Qdrant is running before starting any backend example