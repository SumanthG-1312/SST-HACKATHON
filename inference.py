import os
import json
import time
import asyncio
from typing import List, Optional
from openai import OpenAI
from env.tasks import get_tasks
from env.models import Action

# Mandatory Environment Variables
API_BASE_URL = os.getenv("API_BASE_URL")
MODEL_NAME = os.getenv("MODEL_NAME")
# HF_TOKEN is mapped to API_KEY for the OpenAI client
API_KEY = os.getenv("HF_TOKEN") or os.getenv("OPENAI_API_KEY")

# Configuration Constants
MAX_STEPS = 10
SUCCESS_SCORE_THRESHOLD = 0.8

# Logging Helpers - STRICT FORMAT
def log_start(task: str, env: str, model: str):
    print(f"[START] task=\"{task}\" env=\"{env}\" model=\"{model}\"", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: str = None):
    error_str = f'"{error}"' if error else "null"
    print(f'[STEP] step={step} action="{action}" reward={reward:.2f} done={str(done).lower()} error={error_str}', flush=True)

def log_end(success: bool, steps: int, score: float, rewards: List[float]):
    print(f'[END] success={str(success).lower()} steps={steps} score={score:.2f} rewards={json.dumps(rewards)}', flush=True)

async def run_inference():
    if not API_KEY or not API_BASE_URL or not MODEL_NAME:
        print("Error: API_BASE_URL, MODEL_NAME, and (HF_TOKEN or OPENAI_API_KEY) must be set.")
        return

    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    tasks = get_tasks()
    
    for task in tasks:
        env = task.create_env()
        obs = env.reset()
        
        rewards = []
        steps_taken = 0
        done = False
        
        log_start(task=task.name, env="HelpDesk-v1", model=MODEL_NAME)
        
        try:
            for step in range(1, MAX_STEPS + 1):
                if done:
                    break
                
                # Build Prompt
                prompt = f"""
                You are a customer support agent named Agnes.
                Current Observation: {obs.model_dump_json()}
                
                Your available actions are: read_ticket, search_kb, reply, resolve, escalate.
                Choose the best action to resolve the customer's issue.
                Respond ONLY with a JSON object:
                {{ "type": "...", "ticket_id": "...", "query": "...", "message": "..." }}
                """
                
                try:
                    response = client.chat.completions.create(
                        model=MODEL_NAME,
                        messages=[{"role": "user", "content": prompt}],
                        response_format={ "type": "json_object" }
                    )
                    
                    raw_content = response.choices[0].message.content or "{}"
                    action_data = json.loads(raw_content)
                    action = Action(**action_data)
                    
                    obs, reward, done, info = env.step(action)
                    
                    rewards.append(reward.value)
                    steps_taken = step
                    
                    log_step(step=step, action=action.type, reward=reward.value, done=done)
                    
                except Exception as e:
                    log_step(step=step, action="error", reward=0.0, done=True, error=str(e))
                    done = True
                    break
            
            # Final grading
            final_score = task.grade(env.state())
            final_score = min(max(final_score, 0.0), 1.0)
            success = final_score >= SUCCESS_SCORE_THRESHOLD
            
            log_end(success=success, steps=steps_taken, score=final_score, rewards=rewards)
            
        except Exception as e:
            print(f"Critical error in task execution: {e}")

if __name__ == "__main__":
    asyncio.run(run_inference())
