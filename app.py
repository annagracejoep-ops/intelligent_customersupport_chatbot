
import streamlit as st
import pandas as pd
import numpy as np
import faiss
import torch
import re

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Banking Customer Support Chatbot",
    page_icon="💬",
    layout="centered"
)

st.title("💬 Intelligent Customer Support Chatbot")
st.write("Welcome! Ask questions about common banking issues.")

# --------------------------------------------------
# LOAD MODELS AND DATA
# --------------------------------------------------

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

    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    model.to(device)
    model.eval()

    return faq, index, embedder, tokenizer, model, device


try:
    faq, index, embedder, tokenizer, model, device = load_components()

    if len(faq) != index.ntotal:
        st.error("FAQ dataset and FAISS index do not match.")
        st.stop()

except Exception as e:
    st.error(f"Could not load chatbot components: {e}")
    st.stop()


# --------------------------------------------------
# SECURITY CHECK
# --------------------------------------------------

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


# --------------------------------------------------
# COMMON BANKING QUESTION RESPONSES
# --------------------------------------------------


def common_banking_response(query):

    q = query.lower()
    q = re.sub(r"[^\w\s]", " ", q)
    q = re.sub(r"\s+", " ", q).strip()

    # LOST OR STOLEN DEBIT CARD
    if (
        ("lost" in q or "stolen" in q or "missing" in q)
        and ("card" in q)
    ) or (
        "block my card" in q
        or "block it" in q
        or "freeze my card" in q
    ):

        return (
            "If your debit card is lost or stolen, contact your "
            "bank immediately through its official helpline or "
            "mobile banking app and request that the card be "
            "blocked. Check your recent transactions and report "
            "any unauthorized activity. Never share your PIN or OTP."
        )

    # DUPLICATE TRANSACTION
    if any(word in q for word in [
        "charged twice",
        "double charged",
        "duplicate transaction",
        "charged two times"
    ]):

        return (
            "If you were charged twice, check your transaction "
            "history and identify whether both entries are "
            "completed or one is pending. Save the transaction "
            "details and contact your bank through its official "
            "support channel to raise a dispute."
        )

    # ACCOUNT BALANCE
    if any(word in q for word in [
        "check my balance",
        "account balance",
        "balance enquiry",
        "check balance",
        "check my account balance"
    ]):

        return (
            "You can generally check your account balance using "
            "your bank's official mobile application, internet "
            "banking, ATM or an authorized balance enquiry service. "
            "Use only official banking channels."
        )

    # ATM CASH NOT DISPENSED
    if (
        "atm" in q
        and any(word in q for word in [
            "cash not dispensed",
            "money not received",
            "cash not received",
            "deducted",
            "did not dispense"
        ])
    ):

        return (
            "If your account was debited but the ATM did not "
            "dispense cash, note the ATM location, transaction "
            "time and amount. Check your transaction history "
            "and contact your bank through its official support "
            "channel to report the issue."
        )

    # BANK TRANSFER NOT RECEIVED
    if (
        any(word in q for word in [
            "transfer",
            "payment",
            "sent money",
            "bank transfer"
        ])
        and any(word in q for word in [
            "not arrived",
            "not received",
            "has not arrived",
            "hasn't arrived",
            "not credited",
            "not reached",
            "missing"
        ])
    ):

        return (
            "If your bank transfer has not arrived, check the "
            "transaction status and reference number. Confirm "
            "the recipient details and contact your bank through "
            "its official support channel if the issue continues."
        )

    return None



# --------------------------------------------------
# IMPROVED SEMANTIC FAQ SEARCH
# --------------------------------------------------

def semantic_search(query, top_k=3):

    query_vector = embedder.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, ids = index.search(
        query_vector,
        min(top_k, index.ntotal)
    )

    results = []

    for score, idx in zip(scores[0], ids[0]):

        if idx < 0:
            continue

        results.append({
            "score": float(score),
            "question": faq.iloc[idx]["question"],
            "answer": faq.iloc[idx]["answer"],
            "intent": faq.iloc[idx]["intent"]
        })

    return results


# --------------------------------------------------
# GENERATIVE ANSWER
# --------------------------------------------------

def generate_answer(query, results):

    if not results:
        return (
            "I could not find sufficiently relevant information. "
            "Please contact your bank's official support."
        )

    best_score = results[0]["score"]

    if best_score < 0.48:
        return (
            "I could not find a sufficiently relevant FAQ for "
            "your question. Please contact your bank's official "
            "support for assistance."
        )

    context = "\n".join([
        f"Related question: {item['question']}\n"
        f"Information: {item['answer']}"
        for item in results
        if item["score"] >= 0.48
    ])

    prompt = f"""
You are a banking customer support assistant.

Answer the customer using only the information provided.

Do not invent bank policies, fees, refund periods or timelines.
Do not request passwords, PINs or OTPs.
If the context is insufficient, tell the customer to contact
their bank's official support.

Context:
{context}

Customer question:
{query}

Helpful answer:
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
            max_new_tokens=120,
            num_beams=4,
            early_stopping=True
        )

    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return answer


# --------------------------------------------------
# CHATBOT RESPONSE
# --------------------------------------------------

def chatbot_response(query):

    # First check for common banking questions
    direct_answer = common_banking_response(query)

    if direct_answer:
        return direct_answer

    # Otherwise use semantic FAQ retrieval
    results = semantic_search(query)

    return generate_answer(query, results)


# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])


# --------------------------------------------------
# CUSTOMER INPUT
# --------------------------------------------------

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

                response = chatbot_response(user_query)

            st.write(response)

        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.caption(
    "For account-specific assistance, contact your bank "
    "through its official support channels. Never share "
    "your PIN, password or OTP."
)



   
   
   
