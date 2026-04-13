import os
import streamlit as st
import pickle
import time
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chat_models import ChatOpenAI
from langchain.schema import Document
import requests
from bs4 import BeautifulSoup

try:
    from newspaper import Article
except Exception:
    Article = None

from dotenv import load_dotenv
load_dotenv() 
st.title("Article Reader")
st.sidebar.title("News Article URLs")

urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)

process_url_clicked = st.sidebar.button("Process URLs")
file_path = "faiss_store_openai.pkl"

main_placeholder = st.empty()
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    st.warning("GROQ_API_KEY not found in environment. Set it in .env to query the LLM.")
llm = ChatOpenAI(
    temperature=0.2,
    model_name="llama-3.1-8b-instant",
    openai_api_key=groq_api_key,
    openai_api_base="https://api.groq.com/openai/v1",
)

def fetch_url_text(url: str) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/129.0 Safari/537.36"
        )
    }
    try:
        resp = requests.get(url, headers=headers, timeout=20)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = soup.get_text(" ", strip=True)
        if text and len(text) > 500:
            return text
    except Exception:
        pass

    if Article is not None:
        try:
            art = Article(url)
            art.download()
            art.parse()
            txt = (art.title or "") + "\n\n" + (art.text or "")
            if txt and len(txt) > 300:
                return txt
        except Exception:
            pass
    return ""


if process_url_clicked:
    main_placeholder.text("Data Loading...Started...✅✅✅")
    docs_loaded = []
    st.session_state["processed_urls"] = []
    for u in urls:
        if not u:
            continue
        content = fetch_url_text(u)
        if content:
            docs_loaded.append(Document(page_content=content, metadata={"source": u}))
            st.session_state["processed_urls"].append(u)
    if not docs_loaded:
        main_placeholder.text("No text could be fetched from the provided URLs. Try different links or paste full article URLs.")
        st.stop()
    text_splitter = RecursiveCharacterTextSplitter(
        separators=['\n\n', '\n', '.', ','],
        chunk_size=1000
    )
    main_placeholder.text("Text Splitter...Started...✅✅✅")
    docs = text_splitter.split_documents(docs_loaded)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore_openai = FAISS.from_documents(docs, embeddings)
    main_placeholder.text("Embedding Vector Started Building...✅✅✅")
    time.sleep(2)

    with open(file_path, "wb") as f:
        pickle.dump(vectorstore_openai, f)

query = main_placeholder.text_input("Question: ")
if query:
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            vectorstore = pickle.load(f)
            chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=vectorstore.as_retriever())
            result = chain({"question": query}, return_only_outputs=True)
            st.header("Answer")
            st.write(result["answer"])

            sources = result.get("sources")
            source_documents = result.get("source_documents")
            unique_sources = []
            if sources:
                for s in str(sources).replace(",", "\n").split("\n"):
                    s = s.strip()
                    if s and s not in unique_sources:
                        unique_sources.append(s)
            elif source_documents:
                try:
                    for doc in source_documents:
                        src = (doc.metadata or {}).get("source")
                        if src and src not in unique_sources:
                            unique_sources.append(src)
                except Exception:
                    pass
            if not unique_sources:
                unique_sources = st.session_state.get("processed_urls", [])

            if unique_sources:
                st.subheader("Sources:")
                for src in unique_sources:
                    st.write(src)




