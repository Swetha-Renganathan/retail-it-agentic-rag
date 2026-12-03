import streamlit as st
from agent_graph import build_agent

st.set_page_config(page_title="Retail IT Agentic RAG", layout="wide")
st.title("Retail IT & Operations Diagnostic Agent")
st.caption("Local Stack: Ollama + ChromaDB + LangGraph + DuckDuckGo Fallback")

agent = build_agent()

col1, col2 = st.columns(2)
with col1:
    if st.button("Test 1: Direct Hit (POS Scale Error 44)"):
        st.session_state["query"] = "Register 2 crashed with Error 44 when weighing produce. What is the fix?"
with col2:
    if st.button("Test 2: Fallback Loop (Payment 504 Timeout)"):
        st.session_state["query"] = "Card payments are failing on all registers with a 504 Gateway Timeout. Are our local servers down?"

query = st.text_input("Enter issue report:", value=st.session_state.get("query", ""))

if st.button("Run Diagnostic Agent", type="primary") and query:
    with st.spinner("Executing local state graph..."):
        result = agent.invoke({"question": query, "trace": []})
    st.subheader("Agent Execution Trace (Active Nodes)")
    for step in result["trace"]:
        st.markdown(f"- {step}")

    st.subheader("Final Root-Cause Diagnosis & Action Plan")
    st.markdown(result["generation"])
