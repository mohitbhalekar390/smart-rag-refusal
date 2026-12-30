import streamlit as st
from rag import Chunk, GroundedRAG

st.set_page_config(page_title="Smart RAG Refusal", page_icon="🛡️")
st.title("Smart RAG with Refusal (MP-03.4)")

default_docs = [
    Chunk("Academic Rules p.1", "Minimum 75% attendance is required to sit for end-semester exams."),
    Chunk("Academic Rules p.2", "Assignments submitted after the deadline receive a 10% penalty per day."),
    Chunk("Library Policy p.3", "Books can be borrowed for 14 days; overdue fine is Rs. 5 per day."),
]

threshold = st.slider("Refusal threshold (higher = stricter)", 0.05, 0.70, 0.22, 0.01)
query = st.text_input("Ask a question about the rules:")

if query:
    engine = GroundedRAG(default_docs, threshold=threshold)
    reply, sources, score = engine.answer(query)
    st.caption(f"Top similarity score: {score:.2f}")
    if reply.startswith("I don't know"):
        st.warning(reply)
    else:
        st.success(reply)

    if sources:
        with st.expander("Retrieved sources"):
            for s in sources:
                st.write(f"**{s.source}:** {s.text}")
```[cite: 6, 7]

### Run Karun Paha (Local)
```bash
pip install -r requirements.txt
streamlit run app.py
