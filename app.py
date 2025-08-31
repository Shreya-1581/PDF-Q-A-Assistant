import streamlit as st
import tempfile, os
from dotenv import load_dotenv
from utils import load_pdf, combine_docs, create_vector_store, create_chain

load_dotenv()

st.title("PDF Q&A Assistant")

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        file_path = tmp_file.name

    docs = load_pdf(file_path)
    combined_docs = combine_docs(docs)
    vector_store = create_vector_store(combined_docs)
    retriever = vector_store.as_retriever()

    qa_chain = create_chain(retriever)

    st.success("PDF processed! Ask questions below 👇")

    question = st.text_input("Ask a question about your PDF:")
    if question:
        st.write("**Answer:**", qa_chain.invoke(question))

    os.remove(file_path)
