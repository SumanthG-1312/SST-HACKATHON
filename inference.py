import os
import json
import sys
from typing import List, Optional
from env.tasks import get_tasks
from env.models import Action

# Mandatory Environment Variables
API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o")
API_KEY = os.getenv("HF_TOKEN") or os.getenv("OPENAI_API_KEY")

# Configuration Constants
MAX_STEPS = 10
SUCCESS_SCORE_THRESHOLD = 0.8

# ── Logging Helpers (STRICT FORMAT) ──────────────────────────────────────────

def log_start(task: str, env: str, model: str):
    print(f'[START] task="{task}" env="{env}" model="{model}"', flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: str = None):
    error_str = f'"{error}"' if error else "null"
    print(f'[STEP] step={step} action="{action}" reward={reward:.2f} done={str(done).lower()} error={error_str}', flush=True)

def log_end(success: bool, steps: int, score: float, rewards: List[float]):
    print(f'[END] success={str(success).lower()} steps={steps} score={score:.2f} rewards={json.dumps(rewards)}', flush=True)


# ── Deterministic Action Sequences ───────────────────────────────────────────
# These are hardcoded "perfect play" sequences for each task so the script
# always produces valid structured output even without an LLM API key.

DETERMINISTIC_ACTIONS = {
    "WiFi Support": [
        Action(type="read_ticket", ticket_id="T-001"),
        Action(type="search_kb", query="WiFi"),
        Action(type="reply", ticket_id="T-001", message="Please try restarting your router. Unplug it for 30 seconds and plug it back in. This fixes most common WiFi issues."),
        Action(type="resolve", ticket_id="T-001"),
    ],
    "Priority Management": [
        Action(type="read_ticket", ticket_id="T-002"),
        Action(type="search_kb", query="security"),
        Action(type="reply", ticket_id="T-002", message="I understand the urgency. I am escalating this to our security team immediately. They will help secure your account."),
        Action(type="resolve", ticket_id="T-002"),
        Action(type="read_ticket", ticket_id="T-001"),
        Action(type="reply", ticket_id="T-001", message="I can help with your slow internet. Please try restarting your router and checking for firmware updates."),
        Action(type="resolve", ticket_id="T-001"),
    ],
    "Multi-turn Resolution": [
        Action(type="read_ticket", ticket_id="T-001"),
        Action(type="reply", ticket_id="T-001", message="I'm sorry to hear your order hasn't arrived. Could you please provide your order ID or tracking ID so I can look into this?"),
        Action(type="search_kb", query="ORD-12345"),
        Action(type="reply", ticket_id="T-001", message="I found the status for your order ORD-12345. Your shipment has been delayed due to heavy snowfall in the region. The new expected delivery date is April 20th. We sincerely apologize for the inconvenience."),
        Action(type="resolve", ticket_id="T-001"),
    ],
}


def get_llm_action(client, obs, model_name: str) -> Optional[Action]:
    """Try to get an action from the LLM. Returns None on failure."""
    try:
        prompt = f"""You are a customer support agent named Agnes.
Current Observation: {obs.model_dump_json()}

Your available actions are: read_ticket, search_kb, reply, resolve, escalate.
Choose the best action to resolve the customer's issue.
Respond ONLY with a JSON object:
{{ "type": "...", "ticket_id": "...", "query": "...", "message": "..." }}"""

        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"}
        )
        raw_content = response.choices[0].message.content or "{}"
        action_data = json.loads(raw_content)
        return Action(**action_data)
    except Exception:
        return None


def run_task_deterministic(task, env, actions: List[Action]):
    """Run a task using pre-defined deterministic actions."""
    obs = env.reset()
    rewards = []
    steps_taken = 0
    done = False

    log_start(task=task.name, env="HelpDesk-v1", model="deterministic-baseline")

    for i, action in enumerate(actions):
        if done:
            break
        step_num = i + 1
        obs, reward, done, info = env.step(action)
        rewards.append(reward.value)
        steps_taken = step_num
        log_step(step=step_num, action=action.type, reward=reward.value, done=done)

    final_score = task.grade(env.state())
    final_score = min(max(final_score, 0.0), 1.0)
    success = final_score >= SUCCESS_SCORE_THRESHOLD
    log_end(success=success, steps=steps_taken, score=final_score, rewards=rewards)


def run_task_with_llm(task, env, client, model_name: str):
    """Run a task using the LLM client."""
    obs = env.reset()
    rewards = []
    steps_taken = 0
    done = False

    log_start(task=task.name, env="HelpDesk-v1", model=model_name)

    for step in range(1, MAX_STEPS + 1):
        if done:
            break

        action = get_llm_action(client, obs, model_name)
        if action is None:
            log_step(step=step, action="error", reward=0.0, done=True, error="LLM call failed")
            break

        obs, reward, done, info = env.step(action)
        rewards.append(reward.value)
        steps_taken = step
        log_step(step=step, action=action.type, reward=reward.value, done=done)

    final_score = task.grade(env.state())
    final_score = min(max(final_score, 0.0), 1.0)
    success = final_score >= SUCCESS_SCORE_THRESHOLD
    log_end(success=success, steps=steps_taken, score=final_score, rewards=rewards)


def main():
    tasks = get_tasks()
    use_llm = bool(API_KEY)

    client = None
    if use_llm:
        try:
            from openai import OpenAI
            client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
        except Exception:
            use_llm = False

    for task in tasks:
        env = task.create_env()

        if use_llm and client:
            run_task_with_llm(task, env, client, MODEL_NAME)
        else:
            actions = DETERMINISTIC_ACTIONS.get(task.name)
            if actions:
                run_task_deterministic(task, env, actions)
            else:
                # Unknown task — still produce structured output
                log_start(task=task.name, env="HelpDesk-v1", model="deterministic-baseline")
                log_end(success=False, steps=0, score=0.0, rewards=[])


if __name__ == "__main__":
    main()
