import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from job_roles import job_roles
from utils import extract_text_from_pdf

st.title("AI Resume Analyzer & Job Role Matcher")

uploaded_file = st.file_uploader("Upload your Resume (PDF)", type=["pdf"])

if uploaded_file is not None:
    resume_text = extract_text_from_pdf(uploaded_file)

    documents = list(job_roles.values())
    documents.append(resume_text)

    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(documents)

    similarity = cosine_similarity(vectors[-1], vectors[:-1])

    best_match_index = similarity.argmax()
    best_match_score = similarity[0][best_match_index]

    st.subheader("Best Matched Job Role:")
    st.write(list(job_roles.keys())[best_match_index])

    st.subheader("Match Percentage:")
    st.write(f"{round(best_match_score * 100, 2)}%")