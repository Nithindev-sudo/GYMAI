import streamlit as st
import os
import httpx
from dotenv import load_dotenv
from openai import OpenAI
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

# =========================
# SETUP
# =========================
load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://genailab.tcs.in",
    http_client=httpx.Client(verify=False)
)

st.set_page_config(page_title="Gym AI", layout="centered")
st.title("🏋️ Gym Equipment AI Assistant")

# =========================
# SESSION STATE
# =========================
if "docs" not in st.session_state:
    st.session_state.docs = []

if "embeddings" not in st.session_state:
    st.session_state.embeddings = []

if "df" not in st.session_state:
    st.session_state.df = None

# =========================
# FILE UPLOAD GUARDRAILS
# =========================
uploaded = st.file_uploader("Upload gym document", type=["txt", "csv"])

if uploaded:
    if uploaded.size > 5 * 1024 * 1024:  # 5MB limit
        st.warning("File too large. Maximum allowed size is 5MB.")
        st.stop()

    # CSV
    if uploaded.name.endswith(".csv"):
        try:
            df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")
            st.stop()

        if df.empty:
            st.warning("CSV is empty.")
            st.stop()

        # Convert numeric columns
        numeric_cols = []
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="ignore")
            if np.issubdtype(df[col].dtype, np.number):
                numeric_cols.append(col)

        if not numeric_cols:
            st.warning("No numeric columns detected. Visualization may fail.")

        st.session_state.df = df
        st.dataframe(df)

        # Prepare RAG chunks
        chunks = df.astype(str).apply(lambda x: " | ".join(x), axis=1).tolist()

    # TXT
    else:
        text = uploaded.read().decode(errors="ignore")
        if not text.strip():
            st.warning("Uploaded TXT is empty.")
            st.stop()
        chunks = text.split("\n")

    # Embeddings
    for chunk in chunks:
        if len(chunk.strip()) > 10:
            emb = client.embeddings.create(
                model="azure/genailab-maas-text-embedding-3-large",
                input=chunk
            ).data[0].embedding
            st.session_state.docs.append(chunk)
            st.session_state.embeddings.append(emb)

    st.success("✅ Document processed!")

# =========================
# ROUTER GUARDRAILS
# =========================
def route_query_safe(query):
    if not query or len(query.strip()) < 3:
        return "BLOCK"

    try:
        r = client.chat.completions.create(
            model="azure/genailab-maas-gpt-4.1-nano",
            messages=[{"role":"user","content":f"""
Classify query:
RAG = ask from document
VISUAL = wants chart/graph
GYM = fitness advice
BLOCK = unrelated
Return ONE word.
Query: {query}
"""}]
        )
        route = r.choices[0].message.content.strip().upper()
    except:
        route = "BLOCK"

    # Validate route
    if route not in ["RAG", "VISUAL", "GYM", "BLOCK"]:
        route = "BLOCK"

    # Data availability checks
    if route == "VISUAL" and st.session_state.df is None:
        route = "BLOCK"
    if route == "RAG" and len(st.session_state.docs) == 0:
        route = "BLOCK"

    return route

# =========================
# RAG SEARCH
# =========================
def search_docs(query):
    if not st.session_state.docs:
        return ""

    q_emb = client.embeddings.create(
        model="azure/genailab-maas-text-embedding-3-large",
        input=query
    ).data[0].embedding

    sims = [
        np.dot(q_emb,d)/(np.linalg.norm(q_emb)*np.linalg.norm(d))
        for d in st.session_state.embeddings
    ]
    idx = int(np.argmax(sims))
    return st.session_state.docs[idx]

# =========================
# LLM VISUAL PLANNER WITH GUARDRAILS
# =========================
def llm_visual_plan(query):
    df = st.session_state.df
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    all_cols = df.columns.tolist()

    prompt = f"""
You are a data visualization planner.
Columns: {all_cols}
Numeric columns (for Y only): {numeric_cols}
User query: {query}
Rules:
- chart = bar, line, or pie
- Y must be numeric
- X can be any column
Return JSON only: {{ "chart":"bar/line/pie", "x":"column", "y":"numeric_column" }}
"""
    try:
        r = client.chat.completions.create(
            model="genailab-maas-gpt-4o",
            messages=[{"role":"user","content":prompt}]
        )
        plan = json.loads(r.choices[0].message.content)
    except:
        plan = {}

    # Validation
    plan["chart"] = plan.get("chart", "bar")
    plan["chart"] = plan["chart"] if plan["chart"] in ["bar","line","pie"] else "bar"

    plan["x"] = plan.get("x", all_cols[0])
    plan["x"] = plan["x"] if plan["x"] in all_cols else all_cols[0]

    plan["y"] = plan.get("y", numeric_cols[0] if numeric_cols else None)
    if plan["y"] not in numeric_cols:
        plan["y"] = numeric_cols[0] if numeric_cols else None

    return plan

# =========================
# VISUALIZATION WITH GUARDRAILS
# =========================
def visualize(query):
    df = st.session_state.df
    if df is None or df.empty:
        st.warning("Upload a valid CSV first")
        return

    numeric_cols = df.select_dtypes(include=np.number).columns
    if len(numeric_cols) == 0:
        st.warning("No numeric columns to plot")
        return

    plan = llm_visual_plan(query)
    x, y, chart = plan["x"], plan["y"], plan["chart"]

    if y is None:
        st.warning("No numeric Y column available for plotting")
        return

    # Pie chart safety
    if chart == "pie" and df[x].nunique() > 50:
        st.warning("Too many categories for pie chart, using bar chart instead")
        chart = "bar"

    st.write("📊 Plan:", plan)
    fig, ax = plt.subplots()

    if chart == "bar":
        df.groupby(x)[y].mean().plot(kind="bar", ax=ax)
    elif chart == "line":
        df.groupby(x)[y].mean().plot(kind="line", marker="o", ax=ax)
    elif chart == "pie":
        df.groupby(x)[y].sum().plot(kind="pie", autopct="%1.1f%%", ax=ax)

    plt.ylabel(y)
    st.pyplot(fig)

# =========================
# CHAT HANDLER
# =========================
query = st.chat_input("Ask something...")

if query:
    route = route_query_safe(query)
    st.write("🧭 Route:", route)

    # -------- RAG --------
    if route == "RAG":
        context = search_docs(query)
        if not context:
            st.warning("No document content available for RAG response.")
        else:
            r = client.chat.completions.create(
                model="genailab-maas-gpt-4o",
                messages=[
                    {"role":"system","content":f"""
You are a Gym Assistant.
Answer ONLY from the provided context below.
If not found, respond: 'Not found in document.'

Context:
{context}
"""},
                    {"role":"user","content":query}
                ]
            )
            st.write(r.choices[0].message.content)

    # -------- VISUAL --------
    elif route == "VISUAL":
        visualize(query)

    # -------- GYM --------
    elif route == "GYM":
        r = client.chat.completions.create(
            model="azure_ai/genailab-maas-Llama-3.3-70B-Instruct",
            messages=[
                {"role":"system","content":"""
You are a Gym Assistant.
Answer ONLY general fitness questions.
Do NOT provide medical advice.
If question requires medical advice, respond: 'I am not a medical professional.'
"""}, 
                {"role":"user","content":query}
            ]
        )
        st.write(r.choices[0].message.content)

    # -------- BLOCK --------
    else:
        st.warning("🚫 I'm a Gym Assistant. Out of scope.")
