<div align="center">
  <h1>🛡️ LLM Hallucination Platform</h1>
  <p><b>Production-Grade LLM Hallucination Handling, Monitoring & SLA Platform</b></p>
</div>

<br />

A robust, enterprise-ready architecture to detect, mitigate, and monitor hallucinated content in generative AI, with a specific focus on **RAG (Retrieval-Augmented Generation)** systems.

In regulated industries (Health, Finance, Legal), an LLM hallucination is a data integrity failure. This platform guarantees systemic reliability via deterministic guardrails, automated mitigation workflows, and extensive probabilistic monitoring.

---

## ✨ Key Features

- **🛡️ Deterministic Guardrails**: Go beyond mere prompt engineering by enforcing runtime evaluations.
- **🛠️ Automated Mitigation Engine**: Intervenes to correct non-supported statements inline, actively self-correcting hallucinations *before* they reach the user.
- **📊 Real-time Metrics & SLA Governance**: Enforces 99.9% reliability and sub-2.5s P95 latency SLAs through real-time Prometheus & Grafana monitoring.
- **🧪 Advanced Telemetry**: Complete integration with MLFlow for experiment tracking and offline evaluations.

---

## 🏗️ Architecture Overview

The system acts as an intelligent intermediary proxy between your end-users and external LLM APIs, providing an active shield against unfaithful generation.

#### Core Components:
- **Orchestrator**: Fast-API based central controller managing the end-to-end request lifecycle.
- **RAG Service**: Performs hyper-precise hybrid search and context embedding generation.
- **LLM Gateway**: Handles model abstractions, retries, timeouts, and fallback limits.
- **Validation Service**: Performs strict Reference-Based (Faithfulness) and Reference-Free consistency validation using Natural Language Inference (NLI).
- **Mitigation Engine**: Triggers rule-based fallbacks, strict prompt modifications, and LLM "Self-Correction" routing.

---

## 💡 How It Works (Execution Flow)

1. **Query & Retrieval**: User sends query ➡️ Vector Database retrieves High-Quality Context.
2. **Primary Generation**: The LLM Gateway attempts to answer purely based on retrieved context.
3. **Internal Detection**: An asynchronous Validation Service evaluates if the answer logically derives from (is entailed by) the provided context.
4. **Intervention (If Needed)**: If flagged as a hallucination (Faithfulness Score < Threshold), the Mitigation Engine forces the LLM to rewrite the response or triggers a safety fallback.
5. **Online Monitoring**: All mitigated generations, latency scores, and API costs are exported to Prometheus for Grafana visualizations and immediate PagerDuty alerts if bounds are exceeded.

---

## 📂 Repository Structure

```text
├── src/
│   ├── api/                 # FastAPI Routes and Pydantic Schemas
│   ├── core/                # Core Orchestrator & Configurations
│   ├── rag/                 # Vector Store Retriever operations & Context Assembly
│   ├── detection/           # NLI-Based Entailment, Factuality & Citation Verification
│   ├── mitigation/          # Self-correction workflows & Fallback logic
│   └── monitoring/          # Prometheus Metric Exports
├── tests/                   # Pytest suite
├── docker/                  # Docker ecosystem
└── pyproject.toml           # Poetry Configuration
```

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.10+ and [Poetry](https://python-poetry.org/) installed.

### 2. Environment Setup
Create a `.env` file referencing the expected keys (e.g., `OPENAI_API_KEY`, `PINECONE_API_KEY`, `PINECONE_INDEX`).

### 3. Installation & Run
```bash
# Install dependencies into your local environment
poetry install

# Run the Orchestrator Service
poetry run uvicorn src.api.routes:app --reload
```

---

## 📊 Evaluation, Telemetry & Tracking

### Offline Experimentation
- Uses **MLflow** for robust experiment tracking across diverse RAG pipeline variations, chunking strategies, and foundation models. Track Context Recall and Answer Relevance effortlessly.

### Live Dashboards
- Employs **Prometheus/Grafana** for active production insights:
  - **Hallucination Rate (Rolling 1h)**: The primary reliability indicator.
  - **Mitigation Trigger Rate**: Tracking how often the automatic self-correction initiates.
  - **Token Usage / Model Routing**: Financial costing metrics.
  - **End-to-End Latency**: Monitoring P95 and P99 latency bounds.

---
*Built for uncompromising system-level reliability in critical-use environments.*
