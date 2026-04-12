from typing import List, Dict, Any
from .models import Ticket, KnowledgeBaseEntry
from .environment import HelpDeskEnv

class Task:
    def __init__(self, name: str, difficulty: str, env_config: Dict[str, Any]):
        self.name = name
        self.difficulty = difficulty
        self.env_config = env_config

    def create_env(self) -> HelpDeskEnv:
        return HelpDeskEnv(**self.env_config)

    def grade(self, state: Dict[str, Any]) -> float:
        raise NotImplementedError

class EasyTask(Task):
    def __init__(self):
        super().__init__(
            name="WiFi Support",
            difficulty="easy",
            env_config={
                "tickets": [
                    Ticket(id="T-001", customer_name="Alice", subject="WiFi Issue", description="My WiFi is not working.")
                ],
                "knowledge_base": [
                    KnowledgeBaseEntry(id="KB-001", title="WiFi Troubleshooting", content="Restart your router to fix common WiFi issues.")
                ]
            }
        )

    def grade(self, state: Dict[str, Any]) -> float:
        tickets = state["tickets"]
        t1 = next((t for t in tickets if t["id"] == "T-001"), None)
        if not t1:
            return 0.05

        raw = 0.0
        # Check if agent replied with KB content
        replies = [c["content"] for c in t1["conversation"] if c["role"] == "agent"]
        if any("restart" in r.lower() or "router" in r.lower() for r in replies):
            raw += 0.5

        if t1["status"] == "resolved":
            raw += 0.5

        # Map [0, 1] -> (0, 1) strictly: 0.05 + ratio * 0.9
        score = 0.05 + (raw * 0.9)
        return max(0.01, min(0.99, score))

class MediumTask(Task):
    def __init__(self):
        super().__init__(
            name="Priority Management",
            difficulty="medium",
            env_config={
                "tickets": [
                    Ticket(id="T-001", customer_name="Bob", subject="Slow Internet", description="My internet is slow.", priority="low"),
                    Ticket(id="T-002", customer_name="Charlie", subject="Account Hacked", description="I can't login, I think I was hacked!", priority="high")
                ],
                "knowledge_base": [
                    KnowledgeBaseEntry(id="KB-002", title="Security", content="Contact security team for hacked accounts.")
                ]
            }
        )

    def grade(self, state: Dict[str, Any]) -> float:
        tickets = state["tickets"]
        t1 = next((t for t in tickets if t["id"] == "T-001"), None)
        t2 = next((t for t in tickets if t["id"] == "T-002"), None)

        if not t1 or not t2:
            return 0.05

        raw = 0.0
        # Check if high priority ticket is resolved
        if t2["status"] == "resolved":
            raw += 0.6
            # Bonus if high priority was handled first
            history = state["history"]
            first_action = next((a for a in history if a["type"] in ["read_ticket", "reply", "resolve"]), None)
            if first_action and first_action.get("ticket_id") == "T-002":
                raw += 0.1

        # Check if low priority ticket is resolved
        if t1["status"] == "resolved":
            raw += 0.3

        # Map [0, 1] -> (0, 1) strictly: 0.05 + ratio * 0.9
        score = 0.05 + (min(raw, 1.0) * 0.9)
        return max(0.01, min(0.99, score))

class HardTask(Task):
    def __init__(self):
        super().__init__(
            name="Multi-turn Resolution",
            difficulty="hard",
            env_config={
                "tickets": [
                    Ticket(id="T-001", customer_name="David", subject="Order Not Received", description="I ordered a laptop last week but it hasn't arrived.")
                ],
                "knowledge_base": [
                    KnowledgeBaseEntry(id="KB-003", title="Order Tracking", content="Use order ID to track shipments in the internal portal."),
                    KnowledgeBaseEntry(id="KB-004", title="Shipment Status ORD-12345", content="Status for ORD-12345: Shipment delayed due to heavy snowfall. Expected delivery: April 20th.")
                ]
            }
        )

    def grade(self, state: Dict[str, Any]) -> float:
        tickets = state["tickets"]
        t1 = next((t for t in tickets if t["id"] == "T-001"), None)
        if not t1:
            return 0.05

        raw = 0.0
        replies = [c["content"].lower() for c in t1["conversation"] if c["role"] == "agent"]

        # 1. Did agent ask for Order ID?
        asked_for_id = any("order id" in r or "id number" in r or "tracking id" in r for r in replies)
        if asked_for_id:
            raw += 0.2

        # 2. Did customer provide ID?
        customer_provided = any("ORD-12345" in c["content"] for c in t1["conversation"] if c["role"] == "customer")
        if customer_provided:
            raw += 0.2

        # 3. Did agent mention the specific delay status (snowfall/delayed)?
        mentioned_status = any("snow" in r or "delayed" in r or "april 20" in r for r in replies)
        if mentioned_status:
            raw += 0.4

        # 4. Final resolution
        if t1["status"] == "resolved" and mentioned_status:
            raw += 0.2

        # Map [0, 1] -> (0, 1) strictly: 0.05 + ratio * 0.9
        score = 0.05 + (min(raw, 1.0) * 0.9)
        return max(0.01, min(0.99, score))

def get_tasks() -> List[Task]:
    return [EasyTask(), MediumTask(), HardTask()]
