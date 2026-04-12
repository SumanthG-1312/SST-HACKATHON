from env.tasks import get_tasks
from env.models import Action

def test_easy_task():
    tasks = get_tasks()
    easy = tasks[0]
    env = easy.create_env()
    obs = env.reset()
    
    assert len(obs.tickets) == 1
    assert obs.tickets[0].id == "T-001"
    
    # Simulate agent actions
    env.step(Action(type="search_kb", query="WiFi"))
    env.step(Action(type="reply", ticket_id="T-001", message="Please restart your router."))
    env.step(Action(type="resolve", ticket_id="T-001"))
    
    score = easy.grade(env.state())
    print(f"Easy Task Score: {score}")
    assert score == 1.0

def test_hard_task():
    tasks = get_tasks()
    hard = tasks[2]
    env = hard.create_env()
    obs = env.reset()
    
    # 1. Read ticket
    env.step(Action(type="read_ticket", ticket_id="T-001"))
    # 2. Ask for ID
    env.step(Action(type="reply", ticket_id="T-001", message="Please provide your order id."))
    
    # Check if customer replied
    state = env.state()
    t1 = state["tickets"][0]
    has_customer_reply = any(c["role"] == "customer" and "ORD-12345" in c["content"] for c in t1["conversation"])
    print(f"Customer replied: {has_customer_reply}")
    assert has_customer_reply
    
    # 3. Resolve
    env.step(Action(type="resolve", ticket_id="T-001"))
    
    score = hard.grade(env.state())
    print(f"Hard Task Score: {score}")
    assert score == 1.0

def test_medium_task():
    tasks = get_tasks()
    medium = tasks[1]
    env = medium.create_env()
    env.reset()
    
    # Charlie's ticket (T-002) is high priority
    # Handle T-002 first for bonus
    env.step(Action(type="read_ticket", ticket_id="T-002"))
    env.step(Action(type="resolve", ticket_id="T-002"))
    
    # Handle T-001 (low priority)
    env.step(Action(type="resolve", ticket_id="T-001"))
    
    score = medium.grade(env.state())
    print(f"Medium Task Score: {score}")
    assert score == 1.0

if __name__ == "__main__":
    test_easy_task()
    test_medium_task()
    test_hard_task()
    print("Tests passed!")
