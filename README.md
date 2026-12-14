# Google Gemini ADK Agent Patterns

**Google Gemini ADK Agent Patterns** (`gemini-adk-agent-patterns`) is a code-first architectural blueprint repository demonstrating how to design, orchestrate, evaluate, and scale **autonomous AI agents** and **multi-agent systems** aligned with the **Google Agent Development Kit (ADK)** paradigm (`google-adk`), **Google Gemini**, **Google Gemma**, **LangChain**, **FAISS**, and **CrewAI**.

---

## What Is Google Agent Development Kit (ADK)?

The **Google Agent Development Kit (ADK)** is Google's open-source, code-first Python framework (`Python 3.11+`, `pip install google-adk`) engineered to bridge local agent prototyping and production deployment on **Google Cloud Run**, **Google Kubernetes Engine (GKE)**, and **Vertex AI Agent Engine**.

Rather than relying on brittle monolithic prompts, ADK separates **cognitive reasoning** from **deterministic workflow control**:

1. **Cognitive Reasoning (`LlmAgent` / `Agent`)**
   - Uses Gemini models for dynamic intent understanding, multi-turn dialogue, tool selection, and structured synthesis.
   - Configured declaratively via `model`, `instruction`, `tools`, and `output_key`.

2. **Deterministic Workflow Primitives**
   - **`SequentialAgent` (Assembly Line)**: Executes specialized sub-agents linearly when downstream stages depend on upstream artifacts (e.g., Extract $\rightarrow$ Ground $\rightarrow$ Synthesize).
   - **`ParallelAgent` (Fan-Out / Fan-In)**: Runs independent agents concurrently to aggregate multi-domain evidence with minimal latency.
   - **`LoopAgent` (Iterative Refinement)**: Repeats sub-agent cycles (such as generator-critic or self-correction loops) until convergence or a `max_iterations` bound.

3. **Runners, Sessions & Shared State (`session.state`)**
   - Execution is coordinated by a `Runner` bound to a swappable session backend (such as `InMemorySessionService` locally or managed persistent storage in Vertex AI).
   - Agents exchange intermediate outputs cleanly through shared `session.state` keys (`output_key` and template interpolation) without brittle manual wiring.

4. **Interoperable Tool & Protocol Ecosystem**
   - Equips agents with typed Python functions (auto-described via type hints and docstrings), built-in Google tools (Search, Code Execution), OpenAPI specifications, **Model Context Protocol (MCP)** servers, **Agent-to-Agent (A2A)** delegation, and LangChain/CrewAI adapters.
   - Supports **Agents-as-Tools** and **Human-in-the-Loop (HITL)** confirmation gates for high-stakes actions.

5. **Built-In Evaluation & Cloud-Native Deployment**
   - Provides granular trace inspection across model calls, tool invocations, and delegation steps alongside multi-turn evaluation benchmarks prior to production rollout via `gcloud run deploy --source .` or Vertex AI Agent Engine.

---

## ADK Hierarchical Architecture Mapping

```mermaid
flowchart TB
    Runner["ADK Execution & Shared Runtime (env_config, model_registry, media_codecs)"]
    Runner --> Cognitive["LlmAgent Pattern: Conversational Memory & Multimodal Inspection"]
    Runner --> Sequential["SequentialAgent Pattern: Multi-PDF RAG & Gemma Retrieval"]
    Runner --> ToolUse["Tool-Augmented Agents: Invoice, Nutrition, Talent ATS, NL2SQL, Video"]
    Runner --> MultiAgent["Hierarchical Multi-Agent Crews: Video Editorial & Autonomous News"]
    Runner --> Tuning["Model Evaluation & QLoRA Adaptation: Gemini Variants & Gemma Fine-Tuning"]
```

---

## Implemented ADK Pattern Catalog

Every module in `src/adk_patterns/agents/` applies a distinct ADK architectural pattern backed by the unified runtime layer (`src/adk_patterns/runtime/`):

| # | Pattern Module | ADK Architectural Archetype | Primary Classes |
| :--- | :--- | :--- | :--- |
| 01 | `conversational_memory` | **Stateful `LlmAgent` + Multimodal Input** | `DirectSynthesisAgent`, `StatefulStreamingDialogueAgent`, `MultimodalVisualInspectorAgent` |
| 02 | `document_rag` | **Sequential Retrieval Pipeline** (Extract $\rightarrow$ Split $\rightarrow$ FAISS $\rightarrow$ Ground) | `FaissCorpusIndexer`, `DocumentGroundedQaAgent` |
| 03 | `gemma_retrieval` | **Model-Agnostic Retrieval Agent** (Gemini Embeddings + Groq/Gemma Inference) | `DirectoryFaissBuilder`, `GemmaContextSynthesisAgent` |
| 04 | `invoice_intelligence` | **Multimodal Document Extraction Tool Agent** | `MultilingualInvoiceAgent` |
| 05 | `nutrition_vision` | **Domain-Specialized Vision Analyst Agent** | `DietaryVisionAgent` |
| 06 | `talent_ats` | **Dual-Strategy Evaluator** (Rasterized Vision + Structured JSON Output) | `VisualResumeEvaluatorAgent`, `StructuredJsonAtsAgent` |
| 07 | `nl2sql_analytics` | **Tool-Executing Database Agent** (NL $\rightarrow$ SQLite Synthesis & Query) | `AcademicDatabaseSeeder`, `NaturalLanguageSqlAgent` |
| 08 | `video_transcript` | **External API Tool + Executive Summarizer** | `YoutubeTranscriptAgent` |
| 09 | `multiagent_crews` | **Hierarchical Multi-Agent Delegation** (`Sequential` Researcher + Editor) | `CrewToolRegistry`, `VideoEditorialCrewOrchestrator`, `AutonomousNewsBriefingOrchestrator` |
| 10 | `model_tuning` | **Model Benchmarking & 4-Bit QLoRA Adaptation** | `GeminiCapabilityExplorer`, `GemmaFineTuneConfig`, `GemmaQLoraTrainer` |

Detailed class-level specifications are documented in [PATTERN_CATALOG.md](docs/PATTERN_CATALOG.md).

---

## Repository Structure

```text
gemini-adk-agent-patterns/
├── src/adk_patterns/
│   ├── runtime/                 # AdkRuntimeSettings, GeminiClientFactory, MediaCodecHelper
│   └── agents/
│       ├── conversational_memory/
│       ├── document_rag/
│       ├── gemma_retrieval/
│       ├── invoice_intelligence/
│       ├── nutrition_vision/
│       ├── talent_ats/
│       ├── nl2sql_analytics/
│       ├── video_transcript/
│       ├── multiagent_crews/
│       └── model_tuning/
├── docs/
│   └── PATTERN_CATALOG.md
├── pyproject.toml
├── adk-requirements.txt
└── .env.example
```

---

## Local Development & Deployment Path

### 1. Environment Setup
```bash
python -m venv .venv
pip install -r adk-requirements.txt
cp .env.example .env
```

### 2. Run Pattern Consoles Locally
```bash
# Conversational Memory & Multimodal Inspection
PYTHONPATH=src streamlit run src/adk_patterns/agents/conversational_memory/console_app.py

# Multi-Document Grounded RAG Agent
PYTHONPATH=src streamlit run src/adk_patterns/agents/document_rag/console_app.py

# Natural-Language-to-SQL Analytics Agent
PYTHONPATH=src streamlit run src/adk_patterns/agents/nl2sql_analytics/console_app.py
```

### 3. Production Scaling Path (Google Cloud & ADK)
- **Containerless Cloud Run Rollout**: Package any pattern with `google-adk` `Runner` + `FastAPI` and deploy via `gcloud run deploy --source .`.
- **Vertex AI Agent Engine**: Promote stateful multi-turn agents to managed Vertex AI sessions with enterprise IAM, search grounding, and trace evaluation.
