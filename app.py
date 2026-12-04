
import streamlit as st
import pandas as pd
import numpy as np
import faiss
import torch
import re

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

st.set_page_config(
    page_title="Banking Customer Support Chatbot",
    page_icon="💬",
    layout="centered"
)

st.title("💬 Intelligent Customer Support Chatbot")
st.write(
    "Welcome! Ask questions about common banking issues."
)

@st.cache_resource
def load_components():

    faq = pd.read_csv("faq_data.csv")
    index = faiss.read_index("faq_index.faiss")

    embedder = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model_name = "google/flan-t5-small"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name
    )

    model.to(device)
    model.eval()

    return faq, index, embedder, tokenizer, model, device


try:
    faq, index, embedder, tokenizer, model, device = (
        load_components()
    )

    if len(faq) != index.ntotal:
        st.error("FAQ dataset and FAISS index do not match.")
        st.stop()

except Exception as e:
    st.error(f"Could not load chatbot components: {e}")
    st.stop()


def contains_sensitive_disclosure(query):

    patterns = [
        r"my\s+password\s+is",
        r"my\s+pin\s+is",
        r"my\s+otp\s+is",
        r"password\s*:",
        r"pin\s*:",
        r"otp\s*:"
    ]

    return any(
        re.search(pattern, query.lower())
        for pattern in patterns
    )


def get_answer(query):

    query_vector = embedder.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, ids = index.search(
        query_vector,
        min(3, index.ntotal)
    )

    if ids[0][0] < 0 or scores[0][0] < 0.40:
        return (
            "I could not find sufficiently relevant information. "
            "Please contact your bank's official support."
        )

    context = "\n".join([
        f"Question: {faq.iloc[i]['question']}\n"
        f"Answer: {faq.iloc[i]['answer']}"
        for i in ids[0] if i >= 0
    ])

    prompt = f"""
    You are a helpful banking customer support assistant.
    Use the context to answer the customer's question.
    Do not invent bank policies, fees or timelines.
    Never ask for passwords, PINs or OTPs.
    If information is insufficient, direct the customer
    to official bank support.

    Context:
    {context}

    Customer question:
    {query}

    Answer:
    """

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=120
        )

    return tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )


# CHAT HISTORY
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


# CUSTOMER INPUT
user_query = st.chat_input(
    "Type your banking question..."
)

if user_query:

    if contains_sensitive_disclosure(user_query):

        st.warning(
            "Please do not share your PIN, password or OTP. "
            "Remove confidential information and ask again."
        )

    else:

        st.session_state.messages.append({
            "role": "user",
            "content": user_query
        })

        with st.chat_message("user"):
            st.write(user_query)

        with st.chat_message("assistant"):

            with st.spinner("Preparing your answer..."):
                response = get_answer(user_query)

            st.write(response)

        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })


st.caption(
    "For account-specific assistance, contact your bank "
    "through its official support channels. Never share "
    "your PIN, password or OTP."
)
