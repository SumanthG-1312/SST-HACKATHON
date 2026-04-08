from typing import List, Optional, Union, Dict, Any
from pydantic import BaseModel, Field

class Ticket(BaseModel):
    id: str
    customer_name: str
    subject: str
    description: str
    status: str = "open"  # open, pending, resolved, closed
    priority: str = "medium" # low, medium, high
    conversation: List[Dict[str, str]] = []

class KnowledgeBaseEntry(BaseModel):
    id: str
    title: str
    content: str

class Observation(BaseModel):
    tickets: List[Ticket]
    knowledge_base: List[KnowledgeBaseEntry]
    last_action_result: Optional[str] = None
    available_actions: List[str] = ["read_ticket", "search_kb", "reply", "resolve", "escalate"]

class Action(BaseModel):
    type: str = Field(..., description="Action type: read_ticket, search_kb, reply, resolve, escalate")
    ticket_id: Optional[str] = None
    query: Optional[str] = None
    message: Optional[str] = None

class Reward(BaseModel):
    value: float = Field(..., ge=-1.0, le=1.0)
    reason: str
