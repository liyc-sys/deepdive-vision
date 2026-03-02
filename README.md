# DeepDive Vision

> Agent-driven multi-hop visual question-answer generation pipeline using Wikipedia (KILT) knowledge base exploration

DeepDive Vision is an automated pipeline for generating high-quality, educationally challenging visual QA pairs. An LLM agent explores Wikipedia articles through the [KILT](https://github.com/facebookresearch/KILT) knowledge base, discovers visually rich content (diagrams, charts, photographs), and produces complex multi-hop questions that require both visual understanding and domain knowledge to answer.

## Motivation

Existing visual QA datasets often consist of simple, single-hop questions ("What color is the car?"). Training and evaluating multimodal models on **expert-level** visual reasoning requires questions that:

- Demand domain-specific knowledge (chemistry structures, mathematical proofs, biological diagrams)
- Require multi-hop reasoning across visual and textual information
- Are grounded in real-world, high-quality source material

DeepDive Vision addresses this gap by using an agent-based approach to systematically mine Wikipedia for visually rich articles and generate progressively more challenging QA pairs through iterative LLM refinement.

## Pipeline

```
┌──────────────────┐
│  Domain Sampling  │  Weighted random selection from 62 academic domains
│  (seed.json)      │  (Chemistry, Math, Biology, Physics, CS, ...)
└────────┬─────────┘
         ▼
┌──────────────────┐
│  KILT Search      │  Full-text search over Wikipedia snapshot (MongoDB)
│  (kilt_query.py)  │  → Retrieve candidate articles with visual content
└────────┬─────────┘
         ▼
┌──────────────────┐
│  Image Discovery  │  Extract image URLs from Wikipedia articles
│  & Analysis       │  → LLM vision analysis to assess visual richness
└────────┬─────────┘
         ▼
┌──────────────────┐
│  Simple QA Gen    │  Generate initial question-answer pair from
│                    │  image + article context
└────────┬─────────┘
         ▼
┌──────────────────┐
│  Iterative        │  Multiple LLM rounds to increase difficulty:
│  Complexification │  add multi-hop reasoning, require domain knowledge,
│                    │  integrate cross-article information
└────────┬─────────┘
         ▼
┌──────────────────┐
│  Output           │  JSONL with (image_url, question, answer)
│                    │  + full execution trace for analysis
└──────────────────┘
```

## Features

- **Agent-based exploration**: LLM agent with tool-calling (KILT search, article retrieval, image inspection) navigates Wikipedia autonomously
- **62 academic domains**: Weighted sampling covers Chemistry, Mathematics, Biology, Physics, Computer Science, Medicine, Art History, Music, and 54 more fields
- **Multi-hop question design**: Iterative complexification ensures questions require reasoning across multiple information sources
- **Vision-grounded**: Every question is tied to a specific image with visual elements essential to answering
- **Parallel generation**: ThreadPoolExecutor with configurable workers (default: 10) for scalable dataset creation
- **Full trace logging**: Complete execution history (tool calls, LLM reasoning, iterations) saved alongside outputs
- **Multiple LLM backends**: Supports Claude, GPT, Gemini via unified client abstraction

## Project Structure

```
deepdive-vision/
├── generate_e2hqa_wiki.py          # Main entry point (Wikipedia + KILT pipeline)
├── generate_e2hqa_v3_image.py      # Batch generation with web search fallback
├── e2hqa_generator_wiki.py         # Core generation logic: KILT exploration → QA pair
├── e2hqa_generator_gemini_image.py # Gemini-compatible generator with extended tools
├── llm_utils.py                    # Unified LLM client (Claude / GPT / Gemini)
├── kilt_query.py                   # MongoDB KILT client (search, retrieve, index)
├── test_search_scholar.py          # Web search + Google Scholar API integration
├── test_check.py                   # Content extraction and validation utilities
├── test_visitImg.py                # Image analysis tool (LLM vision inspection)
├── pdf_pipeline.py                 # PDF → image conversion pipeline
├── setup_kilt.sh                   # One-click KILT setup (MongoDB + data import)
├── seed/
│   ├── seed.json                   # Domain distribution weights
│   └── hle_vl.jsonl                # Visual language seed dataset
└── output/
    ├── hle_wiki_*.jsonl            # Generated QA pairs
    └── hle_wiki_*_trace.jsonl      # Full execution traces
```

## Quick Start

### 1. Set up KILT Knowledge Base

```bash
# Installs MongoDB (Docker), downloads Wikipedia snapshot (~35GB),
# imports data, and creates search indexes
bash setup_kilt.sh
```

### 2. Configure Environment

```bash
# Required
export GEMINI_API_KEY="your-api-key"
export GEMINI_BASE_URL="https://api-gateway.example.com/v1"
export GEMINI_MODEL="gemini-2.5-pro"
export MONGO_URI="mongodb://localhost:27017"
```

### 3. Generate QA Pairs

```bash
python generate_e2hqa_wiki.py \
  --seed ./seed/seed.json \
  --output-data ./output/hle_wiki.jsonl \
  --output-trace ./output/hle_wiki_trace.jsonl \
  --model gemini-2.5-pro \
  --max-workers 10 \
  --max-search-iterations 15 \
  --num-samples 200 \
  --mongo-uri mongodb://localhost:27017
```

## Agent Tools

The generation agent has access to the following tools via function calling:

| Tool | Description |
|------|-------------|
| `kilt_search` | Full-text search over the KILT Wikipedia knowledge base |
| `kilt_open` | Retrieve complete article text by title |
| `wiki_images` | Extract all image URLs from a Wikipedia article |
| `visit_img` | Analyze an image using LLM vision capabilities |
| `search` | Web search (Google, Bing) for supplementary information |
| `google_scholar` | Search academic papers for domain-specific context |
| `crop_image` | Crop and focus on specific regions of an image |

## Output Format

**Data file** (`*.jsonl`):
```json
{"image_url": "https://...", "question": "...", "answer": "..."}
```

**Trace file** (`*_trace.jsonl`):
```json
{"image_url": "...", "question": "...", "answer": "...", "trace": [{"tool": "kilt_search", "input": "...", "output": "..."}, ...]}
```

## Dependencies

- Python 3.10+
- MongoDB (via Docker)
- anthropic / openai (LLM clients)
- pymongo (KILT data access)
- PyMuPDF, Pillow (image processing)
- httpx, requests (HTTP)
