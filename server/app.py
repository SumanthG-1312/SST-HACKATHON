from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from env.tasks import get_tasks
from env.models import Action, Observation, Reward

app = FastAPI(title="HelpDesk-v1 OpenEnv")

# State management for the API
# In a real production env, this might use sessions. 
# For this challenge, we'll keep a simple global state or per-task state.
class GlobalState:
    def __init__(self):
        self.tasks = {t.name: t for t in get_tasks()}
        self.current_env = None
        self.current_task_name = None

state_store = GlobalState()

@app.get("/")
def read_root():
    return {"message": "Welcome to HelpDesk-v1 OpenEnv Environment", "tasks": list(state_store.tasks.keys())}

class ResetRequest(BaseModel):
    task_name: Optional[str] = None

@app.post("/reset")
def reset(req: Optional[ResetRequest] = None):
    # Choose default task if none is provided in the body
    task_name = req.task_name if req and req.task_name else list(state_store.tasks.keys())[0]
    
    if task_name not in state_store.tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    
    task = state_store.tasks[task_name]
    state_store.current_env = task.create_env()
    state_store.current_task_name = task_name
    obs = state_store.current_env.reset()
    return obs

@app.post("/step")
def step(action: Action):
    if not state_store.current_env:
        raise HTTPException(status_code=400, detail="Environment not reset. Call /reset first.")
    
    obs, reward, done, info = state_store.current_env.step(action)
    return {
        "observation": obs,
        "reward": reward,
        "done": done,
        "info": info
    }

@app.get("/state")
def get_state():
    if not state_store.current_env:
        raise HTTPException(status_code=400, detail="Environment not initialized.")
    return state_store.current_env.state()

@app.get("/grade")
def grade():
    if not state_store.current_env:
        raise HTTPException(status_code=400, detail="Environment not initialized.")
    
    task = state_store.tasks[state_store.current_task_name]
    score = task.grade(state_store.current_env.state())
    return {"score": score}

def main():
    import uvicorn
    uvicorn.run("server.app:app", host="0.0.0.0", port=7860)

if __name__ == "__main__":
    main()
