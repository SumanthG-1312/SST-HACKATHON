import streamlit as st
import json
from env.tasks import get_tasks
from env.models import Action, Ticket

st.set_page_config(page_title="AI Agnes - HelpDesk v1", page_icon="🎫", layout="wide")

st.title("🎫 AI Agnes: Customer Support OpenEnv")
st.markdown("### Interactive Environment Monitor & Human Baseline")

# Initialize Session State
if "env" not in st.session_state:
    st.session_state.tasks = {t.name: t for t in get_tasks()}
    st.session_state.task_name = list(st.session_state.tasks.keys())[0]
    st.session_state.env = st.session_state.tasks[st.session_state.task_name].create_env()
    st.session_state.history = []
    st.session_state.last_reward = 0
    st.session_state.total_reward = 0

def reset_env():
    task = st.session_state.tasks[st.session_state.task_name]
    st.session_state.env = task.create_env()
    st.session_state.history = []
    st.session_state.total_reward = 0
    st.session_state.last_reward = 0
    st.toast(f"Environment reset for {st.session_state.task_name}")

# Sidebar
with st.sidebar:
    st.header("Task Configuration")
    selected_task = st.selectbox("Select Task", options=list(st.session_state.tasks.keys()), index=0)
    if selected_task != st.session_state.task_name:
        st.session_state.task_name = selected_task
        reset_env()
    
    if st.button("Reset Environment", type="primary", use_container_width=True):
        reset_env()
        
    st.divider()
    st.metric("Total Reward", f"{st.session_state.total_reward:.2f}")
    score = st.session_state.tasks[st.session_state.task_name].grade(st.session_state.env.state())
    st.metric("Task Score", f"{score:.2f}")

# Main Layout
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Active Tickets")
    obs = st.session_state.env._get_observation("")
    
    for ticket in obs.tickets:
        with st.expander(f"**{ticket.id}**: {ticket.subject} ({ticket.priority}) - {ticket.status}", expanded=True):
            st.write(f"**Customer:** {ticket.customer_name}")
            st.write(f"**Description:** {ticket.description}")
            if ticket.conversation:
                st.write("**Conversation History:**")
                for msg in ticket.conversation:
                    role = "🤖 Agent" if msg["role"] == "agent" else "👤 Customer"
                    st.info(f"{role}: {msg['content']}")

    st.subheader("Knowledge Base")
    for kb in obs.knowledge_base:
        with st.expander(f"📚 {kb.title}"):
            st.write(kb.content)

with col2:
    st.subheader("Perform Action")
    action_type = st.selectbox("Action Type", ["read_ticket", "search_kb", "reply", "resolve", "escalate"])
    
    ticket_id = st.text_input("Ticket ID", placeholder="T-001")
    query = st.text_input("KB Query", placeholder="WiFi")
    message = st.text_area("Message", placeholder="Response message...")
    
    if st.button("Execute Action", use_container_width=True):
        action = Action(type=action_type, ticket_id=ticket_id, query=query, message=message)
        obs, reward, done, info = st.session_state.env.step(action)
        
        st.session_state.last_reward = reward.value
        st.session_state.total_reward += reward.value
        st.session_state.history.append({
            "action": action.type,
            "reward": reward.value,
            "result": obs.last_action_result
        })
        
        if done:
            st.success(f"Final Score: {st.session_state.tasks[st.session_state.task_name].grade(st.session_state.env.state()):.2f}")
            st.balloons()
        else:
            st.info(f"Result: {obs.last_action_result}")
            st.write(f"Reward: {reward.value:.2f}")

    st.subheader("Action History")
    for item in reversed(st.session_state.history):
        st.caption(f"{item['action']} -> {item['result']} (Reward: {item['reward']:.2f})")

st.divider()
st.caption("HelpDesk-v1 OpenEnv - Build for SST Hackathon")
