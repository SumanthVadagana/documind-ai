import os
import streamlit as st

from rag import (
    build_vector_database,
    ask_pdf
)

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📄",
    layout="wide"
)

st.title("📄 DocuMind AI")
st.write("Upload a PDF and ask questions about it.")


uploaded_file = st.file_uploader(
    "Choose a PDF",
    type=["pdf"]
)


if uploaded_file is not None:

    pdf_path = os.path.join("data", uploaded_file.name)

    os.makedirs("data", exist_ok=True)

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    if not os.path.exists("vector_store/faiss_index.index"):

        with st.spinner("Creating Vector Database..."):

            build_vector_database(pdf_path)

        st.success("Vector Database Created!")

    st.divider()

    question = st.text_input(
        "Ask a Question"
    )

    if st.button("Ask"):

        if question.strip() == "":

            st.warning("Please enter a question.")

        else:

            with st.spinner("Thinking..."):

                answer = ask_pdf(question)

            st.markdown("## 🤖 Answer")

            st.write(answer)