# Smart RAG with Refusal (MP-03.4)

A grounded Q&A chatbot built with Streamlit and TF-IDF retrieval that answers questions strictly from provided documents and **refuses to answer** ("I don't know") when confidence is below the threshold.

## Features
- **Source Citation:** Every answer includes the exact source document reference.
- **Calibrated Refusal:** Slider to adjust the similarity threshold and avoid hallucinations.
- **Transparency:** Expandable view to inspect retrieved document chunks and similarity scores.

## Tech Stack
- Python
- Streamlit
- Scikit-learn (TF-IDF & Cosine Similarity)
- NumPy

## How to Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/mohitbhalekar390/smart-rag-refusal.git](https://github.com/mohitbhalekar390/smart-rag-refusal.git)
   cd smart-rag-refusal
