import uuid
from typing import List, Dict, Any, Tuple
from .models import Action, Observation, Reward, Ticket, KnowledgeBaseEntry

class HelpDeskEnv:
    def __init__(self, tickets: List[Ticket] = None, knowledge_base: List[KnowledgeBaseEntry] = None):
        self.initial_tickets = tickets or []
        self.initial_kb = knowledge_base or []
        self.tickets = []
        self.kb = []
        self.history = []
        self.max_steps = 10
        self.current_step = 0
        self.reset()

    def reset(self) -> Observation:
        self.tickets = [t.model_copy(deep=True) for t in self.initial_tickets]
        self.kb = [k.model_copy(deep=True) for k in self.initial_kb]
        self.history = []
        self.current_step = 0
        return self._get_observation("Environment reset.")

    def state(self) -> Dict[str, Any]:
        return {
            "tickets": [t.model_dump() for t in self.tickets],
            "kb": [k.model_dump() for k in self.kb],
            "current_step": self.current_step,
            "history": self.history
        }

    def step(self, action: Action) -> Tuple[Observation, Reward, bool, Dict[str, Any]]:
        self.current_step += 1
        self.history.append(action.model_dump())
        
        reward_val = 0.0
        reason = "Action processed."
        result_msg = ""
        done = False

        if action.type == "read_ticket":
            ticket = next((t for t in self.tickets if t.id == action.ticket_id), None)
            if ticket:
                result_msg = f"Read ticket {ticket.id}: {ticket.description}"
                reward_val = 0.05 # Small reward for information gathering
            else:
                result_msg = f"Ticket {action.ticket_id} not found."
                reward_val = -0.1

        elif action.type == "search_kb":
            if action.query:
                matches = [k for k in self.kb if action.query.lower() in k.content.lower() or action.query.lower() in k.title.lower()]
                result_msg = f"Found {len(matches)} KB entries."
                reward_val = 0.05
            else:
                result_msg = "No query provided for KB search."
                reward_val = -0.05

        elif action.type == "reply":
            ticket = next((t for t in self.tickets if t.id == action.ticket_id), None)
            if ticket:
                ticket.conversation.append({"role": "agent", "content": action.message})
                ticket.status = "pending"
                result_msg = f"Replied to ticket {ticket.id}."
                reward_val = 0.1
                # Customer Simulator Logic
                self._simulate_customer_reply(ticket, action.message)
            else:
                result_msg = f"Ticket {action.ticket_id} not found."
                reward_val = -0.1

        elif action.type == "resolve":
            ticket = next((t for t in self.tickets if t.id == action.ticket_id), None)
            if ticket:
                # Basic check: did we at least talk to them?
                has_interacted = len([c for c in ticket.conversation if c["role"] == "agent"]) > 0
                ticket.status = "resolved"
                result_msg = f"Marked ticket {ticket.id} as resolved."
                reward_val = 0.2 if has_interacted else 0.05
            else:
                result_msg = f"Ticket {action.ticket_id} not found."
                reward_val = -0.1

        elif action.type == "escalate":
            ticket = next((t for t in self.tickets if t.id == action.ticket_id), None)
            if ticket:
                ticket.status = "escalated"
                result_msg = f"Escalated ticket {ticket.id} to a human agent."
                reward_val = -0.05 # Minor penalty as we want agent to resolve if possible
            else:
                result_msg = f"Ticket {action.ticket_id} not found."
                reward_val = -0.1

        else:
            result_msg = f"Unknown action: {action.type}"
            reward_val = -0.2

        if self.current_step >= self.max_steps:
            done = True
            reason = "Max steps reached."

        # Check if all tickets are resolved
        if all(t.status == "resolved" for t in self.tickets) and len(self.tickets) > 0:
            done = True
            reward_val += 0.5
            reason = "All tickets resolved!"

        reward = Reward(value=reward_val, reason=reason)
        obs = self._get_observation(result_msg)
        
        return obs, reward, done, {}

    def _simulate_customer_reply(self, ticket: Ticket, agent_message: str):
        """Simulates customer response for specific task scenarios."""
        msg_lower = agent_message.lower()
        
        # Scenario for Hard task: Missing Order ID
        if "order" in ticket.description.lower() and "order id" not in ticket.description.lower():
            if any(phrase in msg_lower for phrase in ["order id", "id number", "tracking id"]):
                if not any("ORD-12345" in c["content"] for c in ticket.conversation):
                    ticket.conversation.append({"role": "customer", "content": "My order ID is ORD-12345. Please check."})
                    ticket.status = "open"
                    return

        # Scenario for "Hacked Account" (Medium task)
        if "hacked" in ticket.description.lower() or "login" in ticket.description.lower():
            if "security" in msg_lower or "team" in msg_lower:
                if not any("security team" in c["content"] for c in ticket.conversation):
                    ticket.conversation.append({"role": "customer", "content": "Thank you for escalating to the security team. I am very worried about my data."})
                    return

        # Generic polite responses
        if any(word in msg_lower for word in ["hello", "hi", "greetings"]):
            ticket.conversation.append({"role": "customer", "content": "Hello! I hope you can help me with my issue."})
        elif "thank" in msg_lower:
            ticket.conversation.append({"role": "customer", "content": "You're welcome! Thanks for the help."})

    def _get_observation(self, last_action_result: str) -> Observation:
        # Hide internal details if necessary, but for now return all visible state
        return Observation(
            tickets=[t.model_copy(deep=True) for t in self.tickets],
            knowledge_base=[k.model_copy(deep=True) for k in self.kb],
            last_action_result=last_action_result
        )
