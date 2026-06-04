import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# FAQ Questions and Answers
faq_questions = [
    "What is AI",
    "What is Python",
    "What is Machine Learning",
    "Who developed Python",
    "What is Streamlit"
]

faq_answers = [
    "AI (Artificial Intelligence) is the ability of computers or software to perform tasks that normally require human intelligence.These tasks include:Understanding language (like reading and writing)Recognizing images, speech, and patterns Learning from data and experience Solving problems and making decisions Generating text, images, music, or code For example: Voice assistants can understand spoken commands. Recommendation systems suggest movies or products you might like. Chatbots like ChatGPT can answer questions and hold conversations. Self-driving systems use AI to interpret their surroundings. Modern AI is typically trained on large amounts of data and uses algorithms—especially a branch called machine learning—to find patterns and improve its performance. Think of AI as software designed to mimic certain aspects of human intelligence, though it does not think or understand the world in the same way humans do. Would you like a simple explanation for beginners, a technical explanation, or examples of how AI is used in everyday life?",
    "Python is a high-level, easy-to-learn programming language used for building software, websites, AI applications, data analysis, automation, and more.",
    "Machine Learning is a subset of AI.",
    "Python was developed by Guido van Rossum.",
    "Streamlit is a Python framework for web apps."
]

# Streamlit UI
st.set_page_config(page_title="FAQ Chatbot")

st.title("🤖 FAQ Chatbot")

user_question = st.text_input("Ask your question")

if st.button("Get Answer"):

    if user_question.strip() == "":
        st.warning("Please enter a question")

    else:
        # Convert text into vectors
        all_questions = faq_questions + [user_question]

        vectorizer = CountVectorizer().fit_transform(all_questions)

        vectors = vectorizer.toarray()

        # Cosine similarity
        similarity = cosine_similarity([vectors[-1]], vectors[:-1])

        index = np.argmax(similarity)

        answer = faq_answers[index]

        st.success(answer)