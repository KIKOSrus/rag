import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dotenv import load_dotenv
load_dotenv()

import streamlit as st

from loader import load_file, split_documents
from vectorstore import build_index, load_index, index_exists
from rag import build_rag_chain, ask, format_sources


st.set_page_config(
    page_title="RAG Чатбот",
    layout="wide",
)

st.title("RAG Чатбот")
st.caption("Задайте вопрос о своих документах")


if "messages" not in st.session_state:
    st.session_state.messages = []

if "chain" not in st.session_state:
    st.session_state.chain = None

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []


with st.sidebar:
    st.header("Документы")

    uploaded_files = st.file_uploader(
        "Загрузите PDF или TXT файлы",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        if st.button("Индексировать документы", type="primary"):
            all_chunks = []

            with st.spinner("Обработка документов..."):
                for uf in uploaded_files:
                    suffix = Path(uf.name).suffix
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(uf.read())
                        tmp_path = tmp.name

                    try:
                        docs = load_file(tmp_path)
                        for doc in docs:
                            doc.metadata["source_file"] = uf.name
                        chunks = split_documents(docs)
                        all_chunks.extend(chunks)
                    except Exception as e:
                        st.warning(f"Не удалось обработать {uf.name}: {e}")

            if all_chunks:
                with st.spinner(f"Построение векторного индекса ({len(all_chunks)} чанков)..."):
                    vectorstore = build_index(all_chunks)
                    st.session_state.chain = build_rag_chain(vectorstore)
                    st.session_state.indexed_files = [f.name for f in uploaded_files]
                    st.session_state.messages = []

                st.success(f"Проиндексировано {len(all_chunks)} чанков из {len(uploaded_files)} файл(ов)!")
            else:
                st.error("Не удалось извлечь содержимое из загруженных файлов.")

    if st.session_state.chain is None and index_exists():
        if st.button("Загрузить существующий индекс"):
            with st.spinner("Загрузка индекса..."):
                vectorstore = load_index()
                st.session_state.chain = build_rag_chain(vectorstore)
            st.success("Индекс загружен!")

    if st.session_state.indexed_files:
        st.divider()
        st.markdown("**Проиндексированные файлы:**")
        for fname in st.session_state.indexed_files:
            st.markdown(f"- `{fname}`")

    st.divider()
    st.markdown("**Быстрый старт:**")
    st.code("pip install -r requirements.txt", language="bash")
    st.code("streamlit run app/dashboard.py", language="bash")


if st.session_state.chain is None:
    st.info("👈 Загрузите документы и нажмите **Индексировать документы** для начала.")
    st.stop()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📄 Источники"):
                st.markdown(msg["sources"])

question = st.chat_input("Задайте вопрос о своих документах...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Думаю..."):
            try:
                answer, sources = ask(st.session_state.chain, question)
                sources_text = format_sources(sources)
            except Exception as e:
                answer = f"Ошибка при генерации ответа: {e}"
                sources_text = ""

        st.markdown(answer)
        if sources_text:
            with st.expander("📄 Источники"):
                st.markdown(sources_text)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources_text,
    })

if st.session_state.messages:
    if st.button("🗑️ Очистить чат", key="clear"):
        st.session_state.messages = []
        if st.session_state.chain:
            st.session_state.chain.clear_memory()
        st.rerun()
