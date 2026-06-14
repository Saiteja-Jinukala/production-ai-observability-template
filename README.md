# 🚀 Production AI Agent Observability Boilerplate

<div align="center">

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3A?style=for-the-badge&logo=chainlink)](https://github.com/langchain-ai/langchain)
[![LangSmith](https://img.shields.io/badge/LangSmith-000000?style=for-the-badge)](https://smith.langchain.com/)
[![Docker](https://img.shields.io/badge/docker-%230db7ed.svg?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

A production-grade, highly-extensible template for deploying, tracing, and monitoring Large Language Model (LLM) agents. Built with **FastAPI**, **LangChain**, and **LangSmith** to solve post-deployment engineering challenges.

[Features](#-key-features) • [Architecture](#-architecture) • [Getting Started](#-getting-started) • [Project Structure](#-project-structure) • [License](#-license)

</div>

---

## 📖 Overview

Deploying an LLM is straightforward; **managing and monitoring it in production is complex**. As application size increases, developers must answer critical questions:
* *Why did a specific user query fail?*
* *How many tokens did an execution consume?*
* *How do we update prompt templates without re-deploying code?*
* *How can we run automated LLM-as-a-judge tests on production datasets?*

This repository provides a clean **production-ready boilerplate** answering these questions. It implements dynamic prompt hub pulls, live execution tracing, automated evaluations, and custom token/latency middleware.

---

## ✨ Key Features

* **⚡ FastAPI Asynchronous API**: High-performance HTTP server ready for concurrent agent workflows, featuring live API validation and a `/health` check.
* **🔍 Full Trace Observability**: Auto-configured tracing using LangSmith, exporting execution graphs, model parameters, tags, and run metadata.
* **📦 Prompt Hub Decoupling**: Dynamically retrieve prompts from the LangSmith Hub at runtime with a automatic local fallback template in case of API or network failure.
* **📊 Application Telemetry**: Custom LangChain callback handlers tracking query latency and token consumption (input, output, and total).
* **🧪 Automated Evaluation**: End-to-end evaluation scripts demonstrating remote dataset seeding, custom keyword matching scoring, and LLM-as-a-judge patterns.
* **🐳 Containerized & Cloud-Ready**: Includes a fully optimized Dockerfile and Render blueprint configuration (`render.yaml`).

---

## 🏗️ Architecture

The template follows a **Decoupled Logic Pattern**, isolating API communication, agent flow execution, and telemetry tracking:

```text
      +-------------------------------------------------------------+
      |                       Application Client                    |
      +------------------------------+------------------------------+
                                     | (POST /chat)
                                     v
      +-------------------------------------------------------------+
      |                 FastAPI Observability Router                |
      |               (deployment/fastapi_app.py)                   |
      +-------+----------------------+----------------------+-------+
              |                      |                      |
              v [Pulls Prompt]       v [Executes]           v [Records metrics]
      +-------+--------+     +-------+--------+     +-------+--------+
      |  Prompt Hub    |     |  LLM Chains &  |     |  Telemetry &   |
      |  Manager       |     |  Agent Logic   |     |  Metric Tracker|
      | (prompt_hub/*) |     |  (tracing/*)   |     | (monitoring/*) |
      +-------+--------+     +-------+--------+     +-------+--------+
              |                      |                      |
              +----------------------+----------------------+
                                     |
                                     v [Intercepts & Traces]
      +-------------------------------------------------------------+
      |                LangSmith Observability Cloud                |
      |               - Tracing  - Prompt Hub  - Eval               |
      +-------------------------------------------------------------+
```

---

## 📂 Project Structure

```text
AI-Observability-And-Production/
├── deployment/
│   ├── dockerfile            # Optimized slim python multi-stage container
│   ├── fastapi_app.py        # Asynchronous FastAPI web application
│   └── render.yaml           # Infrastructure-as-code cloud blueprint
├── evaluation/
│   └── evaluate.py           # Automated LangSmith evaluation pipeline
├── prompt_hub/
│   └── prompt_manager.py     # Prompt Hub interface and local fallback logic
├── monitoring/
│   └── metrics.py            # Latency and token tracking callback handler
├── tracing/
│   └── basic_trace.py        # Standalone tracing simulation script
├── .env.example              # Template environment file
└── requirements.txt          # Python dependencies
```

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.11+ installed.

### 2. Installation
Clone this repository and install the dependencies:
```bash
# Install dependencies
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and configure your API keys:
```bash
cp .env.example .env
```
Open `.env` and set:
* `GEMINI_API_KEY` (or `OPENAI_API_KEY`) to run actual model requests.
* `LANGSMITH_API_KEY`, `LANGSMITH_TRACING=true` to view trace dashboards online.

> [!NOTE]
> If no API keys are provided, the template will run using an built-in **simulated Mock LLM engine** so you can test API structures and routing instantly!

### 4. Running the FastAPI Application
Start the uvicorn development server:
```bash
uvicorn deployment.fastapi_app:app --reload
```
The application will launch on `http://127.0.0.1:8000`. Open your browser to `http://127.0.0.1:8000/docs` to view the interactive Swagger API documentation.

### 5. Testing the API
Trigger a POST request to `/chat` using `curl` or any API client:
```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "Generate a joke", "style": "sarcastic", "topic": "AI"}'
```

#### Sample Response:
```json
{
  "response": "Why did the AI cross the road? Because it was programmed by developers who couldn't write a better joke.",
  "provider": "Google Gemini",
  "metrics": {
    "latency_seconds": 1.2412,
    "prompt_tokens": 12,
    "completion_tokens": 24,
    "total_tokens": 36
  },
  "status": "success"
}
```

---

## 🧪 Running Traces and Evaluations

### Standalone Tracing Demonstration
To run a standalone command-line trace using LangChain callbacks:
```bash
python tracing/basic_trace.py
```
*If LangSmith configuration is missing, this script falls back to console-only execution output logs.*

### Offline & Online Dataset Evaluation
To run automated evaluations against target models:
```bash
python evaluation/evaluate.py
```
This script programmatically checks for the `AI-Observability-Sample-Dataset` on LangSmith, creates it with sample inputs if missing, runs the evaluator, and logs results directly to your LangSmith Dashboard.

---

## 🐳 Docker Deployment

### Build the Image
```bash
docker build -t ai-observability-app -f deployment/dockerfile .
```

### Run the Container
```bash
docker run -p 8000:8000 --env-file .env ai-observability-app
```

---

## 📜 License
This boilerplate is open-source and licensed under the [MIT License](LICENSE).
