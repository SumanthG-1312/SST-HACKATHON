import os
import json
from openai import OpenAI
from env.tasks import get_tasks
from env.models import Action

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def run_baseline():
    tasks = get_tasks()
    results = []

    for task in tasks:
        print(f"Running Task: {task.name} ({task.difficulty})")
        env = task.create_env()
        obs = env.reset()
        done = False
        total_reward = 0
        
        # Simple loop for the agent
        for _ in range(10): # Limit steps for baseline
            prompt = f"""
            You are a customer support agent.
            Current Observation: {obs.model_dump_json()}
            
            Choose the next action from: read_ticket, search_kb, reply, resolve.
            If you have enough information to resolve a ticket, use 'resolve'.
            If you need more info from the customer, use 'reply'.
            If you need info from the knowledge base, use 'search_kb'.
            
            Respond ONLY with a JSON object matching the Action model:
            {{ "type": "...", "ticket_id": "...", "query": "...", "message": "..." }}
            """
            
            try:
                response = client.chat.completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": prompt}],
                    response_format={ "type": "json_object" }
                )
                
                action_data = json.loads(response.choices[0].message.content)
                action = Action(**action_data)
                
                obs, reward, done, info = env.step(action)
                total_reward += reward.value
                print(f"  Step {_ + 1}: Action {action.type}, Reward: {reward.value:.2f}, Result: {obs.last_action_result}")
                
            except Exception as e:
                print(f"  Error in step: {e}")
                break
            
            if done:
                break
        
        final_score = task.grade(env.state())
        results.append({
            "task": task.name,
            "difficulty": task.difficulty,
            "score": final_score,
            "total_reward": total_reward
        })
        print(f"Final Score: {final_score}\n")

    print("--- Summary ---")
    for res in results:
        print(f"{res['task']} ({res['difficulty']}): {res['score']}")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable not set.")
    else:
        run_baseline()
