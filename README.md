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

# HelpDesk-v1 OpenEnv Environment

HelpDesk-v1 is a real-world simulation environment for AI agents designed to model customer support ticketing workflows. It follows the OpenEnv specification and provides a platform for training and evaluating agents on tasks like information retrieval, prioritization, and multi-turn customer interaction.

## Motivation
Customer support is a high-value domain for AI agents. This environment captures the core challenges:
- Navigating a Knowledge Base (KB).
- Managing multiple tickets with varying priorities.
- Handling incomplete information by asking the right questions.

## Action Space
The agent can perform the following actions:
- `read_ticket(ticket_id)`: Get detailed description and history of a ticket.
- `search_kb(query)`: Search the knowledge base for relevant articles.
- `reply(ticket_id, message)`: Send a message to the customer.
- `resolve(ticket_id)`: Mark a ticket as resolved.
- `escalate(ticket_id)`: Pass the ticket to a human agent (higher penalty if misused).

## Observation Space
The observation includes:
- `tickets`: List of all current tickets with their status and priority.
- `knowledge_base`: Accessible knowledge base entries.
- `last_action_result`: Feedback from the previous action.

## Tasks & Difficulty

| Task Name | Difficulty | Description |
|-----------|------------|-------------|
| WiFi Support | Easy | Use a KB article to help a user with a WiFi issue. |
| Priority Management | Medium | Resolve a high-priority "Hacked Account" ticket before a low-priority one. |
| Multi-turn Resolution | Hard | Ask the customer for a missing Order ID before resolving the issue. |

## Reward Function
- **Information Gathering**: +0.05 for reading tickets or searching KB.
- **Progress**: +0.1 for replying to a ticket.
- **Success**: +0.2 for resolving a ticket correctly.
- **Episode Completion**: +0.5 bonus if all tickets are resolved.
- **Penalties**: -0.1 for invalid ticket IDs or empty queries.

## Setup & Usage

### Local Development
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
### Inference Baseline
The mandatory inference script `inference.py` follows the hackathon requirements for logging and environment variables:
1. Set environment variables:
   ```bash
   export API_BASE_URL="https://api.openai.com/v1"
   export MODEL_NAME="gpt-4o"
   export HF_TOKEN="your-key"
   ```
2. Run the inference baseline:
   ```bash
   python inference.py
   ```

### API (FastAPI)
The environment is served via FastAPI for integration with external agents:
- `POST /reset?task_name=...`: Resets the environment for a specific task.
- `POST /step`: Processes an action and returns observation, reward, and done status.

### Dashboard (Streamlit)
A interactive dashboard for manual testing and monitoring:
- Run locally: `streamlit run app.py`
- Select tasks, view tickets, search KB, and execute actions manually.

### Docker
Build and run the environment:
```bash
docker build -t helpdesk-openenv .
docker run -p 7860:7860 helpdesk-openenv
```

## Baseline Scores
The baseline script using `gpt-4o` typically achieves:
- WiFi Support: 1.0
- Priority Management: 0.7 - 1.0
- Multi-turn Resolution: 0.6 - 1.0
