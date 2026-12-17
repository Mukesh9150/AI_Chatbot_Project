
import os
import pandas as pd
import streamlit as st

from dotenv import load_dotenv
from google import genai
from google.genai import types

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------
# 1. Load environment variables
# --------------------------------

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    st.error("Gemini API key not found. Check your .env file.")
    st.stop()

# --------------------------------
# 2. Initialize Gemini client
# --------------------------------

client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-3.8-flash"

# --------------------------------
# 3. Load FAQ dataset
# --------------------------------

@st.cache_data
def load_dataset():

    df = pd.read_csv("faq_dataset.csv")

    df["question"] = df["question"].fillna("")
    df["answer"] = df["answer"].fillna("")

    return df

df = load_dataset()

# --------------------------------
# 4. Create TF-IDF vectorizer
# --------------------------------

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

faq_vectors = vectorizer.fit_transform(
    df["question"]
)

# --------------------------------
# 5. Retrieve relevant FAQ
# --------------------------------

def retrieve_faq(user_question):

    query_vector = vectorizer.transform(
        [user_question]
    )

    similarities = cosine_similarity(
        query_vector,
        faq_vectors
    ).flatten()

    best_index = similarities.argmax()
    best_score = similarities[best_index]

    if best_score < 0.10:
        return "No relevant FAQ found."

    result = df.iloc[best_index]

    return (
        f"Question: {result['question']}\n"
        f"Answer: {result['answer']}"
    )

# --------------------------------
# 6. Generate AI response
# --------------------------------

def generate_response(user_question):

    faq_context = retrieve_faq(user_question)

    prompt = f"""
    Relevant information from FAQ dataset:
    {faq_context}

    User question:
    {user_question}

    Answer clearly and accurately.
    Use the FAQ information when relevant.
    If the FAQ does not contain the answer,
    answer using your general knowledge.
    Do not invent facts.
    """

    response = client.interactions.create(
        model=MODEL_NAME,
        input=prompt,
        system_instruction=(
            "You are a helpful AI assistant. "
            "Give clear, simple and accurate answers."
        ),
        previous_interaction_id=st.session_state.get(
            "previous_interaction_id"
        )
    )

    st.session_state.previous_interaction_id = (
        response.id
    )

    return response.output_text

# --------------------------------
# 7. Streamlit application
# --------------------------------

st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Chatbot")
st.caption("Python + Generative AI + Gemini API")

# Initialize chat history

if "messages" not in st.session_state:
    st.session_state.messages = []

if "previous_interaction_id" not in st.session_state:
    st.session_state.previous_interaction_id = None

# Sidebar

with st.sidebar:

    st.header("Chat Settings")

    st.write("Model:", MODEL_NAME)

    if st.button("Clear Chat"):

        st.session_state.messages = []

        st.session_state.previous_interaction_id = None

        st.rerun()

# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

# User input

user_question = st.chat_input(
    "Ask me anything..."
)

if user_question:

    # Display user message

    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.markdown(user_question)

    # Generate AI response

    with st.chat_message("assistant"):

        with st.spinner("AI is thinking..."):

            try:

                answer = generate_response(
                    user_question
                )

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:

                st.error(
                    f"Something went wrong: {e}"
                )