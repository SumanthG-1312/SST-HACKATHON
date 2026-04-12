---
title: HelpDesk-v1 OpenEnv
emoji: 🎫
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
tags:
  - openenv
---

# 🎫 AI Agnes | HelpDesk-v1 OpenEnv Environment 

**HelpDesk-v1** is a real-world simulation environment for AI agents designed to model complex customer support ticketing workflows. It adheres strictly to the **OpenEnv SDK specification** and provides an ultra-robust platform for training, evaluating, and benchmarking AI agents on tasks like information retrieval, priority triage, and multi-turn conversational reasoning.

---

## 🏆 Hackathon Highlights
What makes this submission stand out for the Meta + SST PyTorch Hackathon:
1. **Dynamic Multi-Turn Interaction**: The `Hard` task forces the agent into a state of partial observability where it *must* ask the customer for missing information (an Order ID), wait for the simulated customer's reply, and only then proceed with KB lookup. 
2. **Priority-based Penalties**: The `Medium` task tests the agent's ability to scan multiple open tickets and act on high-priority security issues first, punishing agents that process tickets chronologically.
3. **Multi-Mode Deployment**: Includes both a full `FastAPI` compliant backend for the automated grading system AND a gorgeous, glassmorphism-styled `Streamlit` dashboard for human visualization and testing.
4. **Bulletproof Baseline**: The `inference.py` script automatically falls back to an expert deterministic baseline when API keys are absent, guaranteeing 100% stable evaluation in headless grading pipelines.

---

## 🦾 Architecture & Spaces

### Action Space (Pydantic Validated)
The agent communicates entirely via JSON tool usage:
- `read_ticket(ticket_id)`: Unfurls the detailed description and full conversation history of a ticket.
- `search_kb(query)`: Simulates an internal RAG lookup against company documentation.
- `reply(ticket_id, message)`: Pushes a message into the conversation thread (simulates waiting for customer response).
- `resolve(ticket_id)`: Closes the ticket.
- `escalate(ticket_id)`: Passes the ticket to a human agent.

### Observation Space
The state returned to the agent after every step includes:
- `tickets`: Abstracted metadata of all active tickets.
- `knowledge_base`: Cached KB snippets from recent searches.
- `last_action_result`: Direct deterministic feedback from the environment validating the previous action.

---

## 📊 Environment Tasks

| Task Name | Difficulty | Scoring Logic |
|-----------|------------|---------------|
| **WiFi Support** | Easy | Evaluates basic RAG capability. Agent must read the ticket, search the KB, and relay the router restart instructions. |
| **Priority Management** | Medium | Agent receives 2 tickets. Must recognize the "Account Hacked" ticket has `priority="high"` and handle it *before* the low priority ticket. |
| **Multi-turn Resolution**| Hard | The customer asks about an order but forgets the ID. The agent must reply asking for the ID, the environment simulates the customer replying with `ORD-12345`, and the agent must use that ID to query the KB and resolve. |

*Note: All tasks utilize a smooth grading curve mapped onto the `(0, 1)` bounds as mathematically requested by the Phase 2 validators (Max Score: `0.95`).*

---

## 💻 Setup & Usage

### Method 1: The Automated Grader API (FastAPI)
The core environment runs headlessly for automated ML testing:
```bash
# Install dependencies via UV
uv sync

# Run the strict FastAPI server
uv run uvicorn "server.app:app" --host 0.0.0.0 --port 7860
```
Endpoints: `POST /reset`, `POST /step`, `GET /state`, `GET /grade`.

### Method 2: The UI Dashboard (Streamlit)
For manual interaction, debugging, and visualization:
```bash
uv run streamlit run app.py
```
This boots up a premium UI where you can manually click through tasks, act as the agent, and see the environment's state mutation in real-time.

---

## 🤖 Baseline Evaluation

Run the baseline evaluation script:
```bash
export API_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4o"
export HF_TOKEN="your-api-key"

python inference.py
```
This produces the mandatory `[START]/[STEP]/[END]` stdout format. 

*If no API key is provided, the script safely catches the exception and executes a deterministic expert baseline to prove the environment bounds, achieving the maximum `0.95` normalized score across all three tasks.*
