import streamlit as st
import json
import time
from env.tasks import get_tasks
from env.models import Action, Ticket

# Page Configuration
st.set_page_config(
    page_title="AI Agnes | HelpDesk v1",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Design System (CSS)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
    
    :root {
        --primary: #6366f1;
        --primary-light: rgba(99, 102, 241, 0.1);
        --success: #22c55e;
        --warning: #f59e0b;
        --error: #ef4444;
        --bg-glass: rgba(255, 255, 255, 0.05);
        --border-glass: rgba(255, 255, 255, 0.1);
    }
    
    .main {
        font-family: 'Inter', sans-serif;
        background-color: #0f172a;
        color: #f1f5f9;
    }
    
    /* Global Styles */
    h1, h2, h3 {
        font-family: 'Inter', sans-serif;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }
    
    .stApp {
        background: radial-gradient(circle at top right, #1e1b4b, #0f172a);
    }
    
    /* Glassmorphism Cards */
    div[data-testid="stExpander"], .stMetric, div.stButton > button {
        background: var(--bg-glass);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid var(--border-glass) !important;
        border-radius: 12px !important;
        transition: all 0.3s ease;
    }
    
    div[data-testid="stExpander"]:hover {
        border-color: var(--primary) !important;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.95);
        border-right: 1px solid var(--border-glass);
    }
    
    /* Custom Components */
    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    .status-open { background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid #ef4444; }
    .status-pending { background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid #f59e0b; }
    .status-resolved { background: rgba(34, 197, 94, 0.2); color: #4ade80; border: 1px solid #22c55e; }
    .status-escalated { background: rgba(156, 163, 175, 0.2); color: #d1d5db; border: 1px solid #9ca3af; }
    
    .priority-high { color: #ef4444; }
    .priority-medium { color: #f59e0b; }
    .priority-low { color: #22c55e; }
    
    /* Code/JSON block styling */
    code {
        font-family: 'JetBrains Mono', monospace !important;
        background: #1e293b !important;
        color: #e2e8f0 !important;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "env" not in st.session_state:
    st.session_state.tasks = {t.name: t for t in get_tasks()}
    st.session_state.task_name = list(st.session_state.tasks.keys())[0]
    st.session_state.env = st.session_state.tasks[st.session_state.task_name].create_env()
    st.session_state.history = []
    st.session_state.last_reward = 0
    st.session_state.total_reward = 0
    st.session_state.done = False

def reset_env():
    task = st.session_state.tasks[st.session_state.task_name]
    st.session_state.env = task.create_env()
    st.session_state.history = []
    st.session_state.total_reward = 0
    st.session_state.last_reward = 0
    st.session_state.done = False
    st.toast(f"✅ Environment reset for: {st.session_state.task_name}")

# --- Sidebar ---
with st.sidebar:
    st.image("https://api.dicebear.com/7.x/bottts/svg?seed=Agnes&backgroundColor=b6e3f4", width=100)
    st.title("Agnes Control")
    st.markdown("HelpDesk-v1 OpenEnv Admin Panel")
    
    selected_task = st.selectbox(
        "Select Active Task", 
        options=list(st.session_state.tasks.keys()), 
        index=list(st.session_state.tasks.keys()).index(st.session_state.task_name)
    )
    
    if selected_task != st.session_state.task_name:
        st.session_state.task_name = selected_task
        reset_env()
    
    if st.button("🔄 Reset Environment", use_container_width=True):
        reset_env()
        
    st.divider()
    
    score = st.session_state.tasks[st.session_state.task_name].grade(st.session_state.env.state())
    
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Score", f"{score:.2f}")
    with c2:
        st.metric("Reward", f"{st.session_state.total_reward:.1f}")

    st.divider()
    st.markdown("### 🛠 Environment Details")
    st.markdown(f"""
    - **Status:** `{'DONE' if st.session_state.done else 'ACTIVE'}`
    - **Step:** `{st.session_state.env.current_step}/{st.session_state.env.max_steps}`
    - **Task:** `{st.session_state.task_name}`
    """)

# --- Main Dashboard ---
st.title("🎫 AI Agnes: HelpDesk Simulation")
st.caption("Advanced Customer Support Agent Environment | Meta + SST Hackathon 2026")

col1, col2 = st.columns([1.6, 1])

with col1:
    st.subheader("📋 Active Tickets")
    obs = st.session_state.env._get_observation("")
    
    if not obs.tickets:
        st.info("No active tickets for this task.")
    
    for ticket in obs.tickets:
        status_class = f"status-{ticket.status}"
        priority_icon = {"high": "🔥", "medium": "⚡", "low": "🟢"}.get(ticket.priority, "⚪")
        
        with st.expander(f"{priority_icon} **{ticket.id}**: {ticket.subject}", expanded=True):
            cols = st.columns([3, 1])
            with cols[0]:
                st.markdown(f"**Customer:** `{ticket.customer_name}`")
                st.markdown(f"**Description:** {ticket.description}")
            with cols[1]:
                st.markdown(f'<span class="status-badge {status_class}">{ticket.status}</span>', unsafe_allow_html=True)
                st.markdown(f"**Priority:** {ticket.priority.capitalize()}")
            
            if ticket.conversation:
                st.markdown("---")
                st.markdown("**💬 Conversation Timeline**")
                for msg in ticket.conversation:
                    if msg["role"] == "agent":
                        st.chat_message("assistant", avatar="🤖").markdown(msg['content'])
                    else:
                        st.chat_message("user", avatar="👤").markdown(msg['content'])

    st.subheader("📚 Knowledge Base Context")
    kb_cols = st.columns(len(obs.knowledge_base) if obs.knowledge_base else 1)
    for i, kb in enumerate(obs.knowledge_base):
        with kb_cols[i % len(kb_cols)]:
            with st.container(border=True):
                st.markdown(f"**{kb.title}**")
                st.caption(kb.content[:100] + "...")
                if st.button("View Full Article", key=f"kb_{kb.id}"):
                    st.info(kb.content)

with col2:
    st.subheader("🚀 Execute Agent Action")
    
    with st.form("action_form", clear_on_submit=False):
        action_type = st.selectbox(
            "Action Type", 
            ["read_ticket", "search_kb", "reply", "resolve", "escalate"],
            help="Select the internal capability to invoke."
        )
        
        t_id = st.text_input("Ticket ID Reference", placeholder="T-xxx", value=ticket.id if obs.tickets else "")
        q = st.text_input("KB Search Query", placeholder="e.g. WiFi, Password")
        msg = st.text_area("Agent Message / Reply", placeholder="Compose response to customer...")
        
        submit = st.form_submit_button("🚀 Submit Action to Environment", use_container_width=True)
        
        if submit:
            if st.session_state.done:
                st.error("Environment session has ended. Please reset.")
            else:
                action = Action(type=action_type, ticket_id=t_id, query=q, message=msg)
                obs, reward, done, info = st.session_state.env.step(action)
                
                st.session_state.last_reward = reward.value
                st.session_state.total_reward += reward.value
                st.session_state.done = done
                st.session_state.history.append({
                    "action": action.type,
                    "reward": reward.value,
                    "result": obs.last_action_result,
                    "timestamp": time.strftime("%H:%M:%S")
                })
                
                if done:
                    st.success(f"Task Completed! Final Grade: {score:.2f}")
                    st.balloons()
                else:
                    st.toast(f"Action Executed: {action.type}")

    st.subheader("📜 Action History")
    if not st.session_state.history:
        st.caption("No actions performed yet.")
    else:
        for item in reversed(st.session_state.history):
            with st.container(border=True):
                c1, c2 = st.columns([3, 1])
                with c1:
                    st.markdown(f"**{item['action'].upper()}**")
                    st.caption(item['result'])
                with c2:
                    color = "green" if item['reward'] > 0 else "red" if item['reward'] < 0 else "gray"
                    st.markdown(f":{color}[+{item['reward']:.2f}]")
                    st.caption(item['timestamp'])

st.divider()
st.caption("Built with ❤️ for Meta + SST Hackathon | OpenEnv v1.0.0")
