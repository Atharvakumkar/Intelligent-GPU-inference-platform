# Project Progress Report: Intelligent Multi-Model GPU Inference Platform (Phases 0–6)

## 1. What We Are Building (In Simple Words)
Most AI applications send every user question—whether it is a quick factual lookup or a difficult system-design problem—to one giant, expensive AI model. That wastes GPU money on easy prompts and slows down response times when traffic spikes.

We are building a **smart traffic-control platform for AI models** completely from scratch. When a user sends a prompt to our single API endpoint:
1. Our **API Gateway** checks their API key, rate limits, and input safety.
2. Our **Request Classifier** judges whether the prompt is **Simple**, **Moderate**, or **Complex**.
3. Our **Intelligent Routing Engine** checks live queue lengths, GPU/VRAM usage, speed, health, and cost to pick the best model tier (**Small**, **Medium**, or **Large**).
4. **Redis** manages per-tier queues, request status, and live telemetry so Kubernetes and KEDA can later scale each model independently from `0` to `N` replicas.

---

## 2. Progress Overview

| Phase | Milestone | Status | Key Outcome |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Architecture & Planning | Completed | Designed the 5-layer architecture, chose Qwen 2.5 models, mapped client flow, and created the architecture diagram. |
| **Phase 1** | Laptop Environment Setup | Completed | Configured `.wslconfig` safely, verified Docker + RTX 3050 GPU passthrough, and installed all CLI tools. |
| **Phase 2** | Repository & GitHub Setup | Completed | Created the clean folder layout in native WSL2 Linux storage, set up `.venv`, and pushed to GitHub. |
| **Phase 3** | FastAPI API Gateway | Completed | Built shared schemas/logging/config, API key auth, rate limiting, timeouts, and `/v1/infer`. |
| **Phase 4** | Intelligent Routing Engine | Completed | Built multi-factor scoring (complexity, queue, GPU, latency, cost), circuit breakers, and anti-loop fallback. |
| **Phase 5** | Request Classifier & Integration | Completed | Built the isolated hybrid classifier (LLM + heuristic fallback) and wired Classifier + Router into the Gateway. |
| **Phase 6** | Redis Integration | Completed | Connected live Docker Redis for per-tier queues, request state tracking, cached results, and telemetry-driven routing (35/35 tests passing). |

---

## 3. Phase-by-Phase Breakdown

### Phase 0: Architecture Blueprint & Model Choices
Before writing code, we designed the platform into five clean layers:
* **Front Door & Brain (CPU):** FastAPI Gateway, isolated Request Classifier, and Intelligent Routing Engine.
* **Queues & History (CPU):** Redis (fast queues, state, telemetry cache) and PostgreSQL (permanent audit logs without saving private user prompts).
* **AI Model Engines (GPU):** Three isolated vLLM model tiers (**Small**, **Medium**, **Large**).
* **Autoscaling (Kubernetes):** KEDA (pod-level scale-to-zero) + GKE Cluster Autoscaler (GPU node provisioning).
* **Observability (CPU):** Prometheus, NVIDIA DCGM Exporter, kube-state-metrics, and 8 Grafana dashboards.

**Selected Open-Source Models (Qwen 2.5 Instruct family):**
* **Classifier:** `Qwen2.5-1.5B-Instruct` (fast structured JSON difficulty labeling)
* **Small Tier:** `Qwen2.5-3B-Instruct` (simple factual questions, lowest latency & cost)
* **Medium Tier:** `Qwen2.5-7B-Instruct` (explanations, summaries, general coding)
* **Large Tier:** `Qwen2.5-14B-Instruct` (multi-step reasoning, architecture, complex analysis)

We also established our **hardware reality**: three vLLM models cannot fit together on a single 16GB T4 GPU or on your laptop's 6GB RTX 3050. Locally, we use lightweight mock model servers to test routing and scaling for free, run only one small real model at a time on the RTX 3050 for experiments, and use dedicated GCP GPU node pools only at the end.

---

### Phase 1: Local Development Environment Setup
To protect your laptop (16GB RAM, RTX 3050 6GB VRAM, Windows 11 + WSL2 Ubuntu) from freezing under Docker and Kubernetes workloads, we:
1. Created `C:\Users\<Username>\.wslconfig` capping WSL2 at **10GB RAM**, **6 CPU cores**, and **4GB swap**.
2. Verified Docker Desktop integration and confirmed Docker containers can access your **RTX 3050 GPU** (`nvidia-smi`).
3. Installed and verified all core engineering tools:
   * **Python** `3.12.3`
   * **Git** `2.43.0`
   * **kubectl** `v1.38.0` (with Kustomize `v5.8.3`)
   * **kind** `0.33.0` (local Kubernetes)
   * **Helm** `v3.22.2`
   * **Terraform** `v1.17.3`

---

### Phase 2: Project Repository & GitHub Setup
* Created the project inside native WSL2 Linux storage (`~/projects/intelligent-gpu-inference-platform`) for fast Docker builds and clean Linux permissions.
* Set up `.gitignore` (keeping `.venv/`, `.env`, and Terraform state out of Git), `pyproject.toml` (dependencies, `ruff` linter, `pytest` config), `.env.example`, and `README.md`.
* Created an isolated Python virtual environment (`.venv`) and pushed the repository to GitHub (`intelligent-gpu-inference-platform`).

---

### Phase 3: FastAPI API Gateway & Shared Foundation
Built the platform's front door and shared core libraries:
* **`shared/config.py`**: Loads settings safely from environment variables.
* **`shared/logging.py`**: Outputs structured single-line JSON logs stamped with `request_id`.
* **`shared/schemas.py`**: Enforces strict Pydantic input rules (blocks blank prompts, oversized token requests, and unknown JSON fields).
* **`services/api_gateway/security.py`**: Validates Bearer API keys using constant-time comparison and enforces a per-key 60-second sliding-window rate limit (`429 Too Many Requests` + `Retry-After`).
* **`services/api_gateway/main.py`**: Exposes `/health`, `/ready`, and `POST /v1/infer` with unique `req_*` IDs, operational response headers (`X-Request-ID`, `X-Selected-Model`, `X-Routing-Tier`), and hard timeout protection (`504 Gateway Timeout`).

---

### Phase 4: Intelligent Routing Engine
Built the decision-making core inside `services/routing_engine/`:
* **`models.py`**: Defines each tier's cost per 1k tokens, latency target, max queue size, and live `TierTelemetry` snapshots.
* **`circuit_breaker.py`**: Automatically trips a tier to `OPEN` after consecutive failures so traffic bypasses broken endpoints until they recover.
* **`engine.py`**: Scores every healthy, unvisited tier from `0` to `1` using five weighted signals—**complexity fit, queue depth, GPU & VRAM utilization, rolling P95 latency, and estimated cost**. Dynamically adjusts weights for `balanced`, `cost_optimized`, and `low_latency` preferences, and tracks `visited_tiers` to prevent infinite routing loops.

---

### Phase 5: Hybrid LLM Request Classifier & Gateway Integration
* **`services/classifier/classifier.py`**: Built an isolated classifier with zero infrastructure privileges. Supports both **lightweight LLM mode** (OpenAI-compatible endpoint with `<user_prompt>` prompt-injection isolation and strict Pydantic JSON validation) and **heuristic mode** (instant, zero-cost classification that also serves as an automatic fail-safe if the LLM endpoint times out or returns bad JSON).
* Wired both `RequestClassifier` and `IntelligentRoutingEngine` into `services/api_gateway/main.py` with bounded fallback retries (max 2 attempts) and clean `503 Service Unavailable` handling when all tiers are down.

---

### Phase 6: Redis Integration
Connected real operational state and KEDA-ready queueing:
* **`redis/redis.conf`**: Lightweight Redis 7 configuration capped at 256MB RAM (`volatile-lru`) running locally in Docker (`inference-redis`).
* **`shared/redis_store.py`**: Async `RedisStore` managing:
  * Per-tier FIFO queues (`queue:tier:small`, `queue:tier:medium`, `queue:tier:large`)
  * Single-pipeline queue-depth lookups
  * Request lifecycle state tracking (`QUEUED → PROCESSING → COMPLETED / FAILED`) with TTL expiration
  * Temporary result caching and live GPU/VRAM/health telemetry caching
* **`services/api_gateway/main.py`**: Added FastAPI lifespan Redis pool management, upgraded `/ready` to verify live Redis connectivity (`503` if Redis is down), added `GET /v1/requests/{request_id}` to inspect state and cached outputs, and verified live routing against Docker Redis.

**Current Quality Status:** `ruff check .` passes with **0 errors**, and `pytest -v` passes **35/35 unit tests** with **0 warnings**, all committed and pushed to GitHub.

---

## 4. What Comes Next
* **Phase 7: PostgreSQL Integration** — Permanent audit logging of request metadata, routing decisions, latency, status, and estimated cost (without storing sensitive user prompts).
* **Phases 8–10: Model Services & Docker** — Build local mock vLLM servers, run a limited real quantized model experiment on your RTX 3050, and containerize the stack.
* **Phases 11–14: Local Kubernetes, KEDA & Monitoring** — Deploy to `kind`, configure independent KEDA scale-to-zero, and build all 8 Prometheus/Grafana dashboards.
* **Phases 15–19: Terraform, CI/CD, GCP & Benchmarking** — Automate GCP infrastructure, add GitHub Actions pipelines, run Locust baseline vs. intelligent-routing benchmarks, and finalize documentation.