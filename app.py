import os
import tempfile
import streamlit as st
from database import DatabaseManager
from search_engine import SemanticSearchEngine

st.set_page_config(
    page_title="DocuSense — Умный поиск по конспектам",
    page_icon="📚",
    layout="wide",
)

@st.cache_resource
def load_engine() -> SemanticSearchEngine:
    db = DatabaseManager("docusense.db")
    return SemanticSearchEngine(db_manager=db)

engine = load_engine()

st.title("📚 DocuSense: Интеллектуальный поиск по конспектам")
st.caption(f"Мультиязычный гибридный поиск (RU/EN) + Википедия | Вычисления: **{engine.device.upper()}**")

with st.sidebar:
    st.header("1. Загрузка PDF-материалов")
    subject_input = st.selectbox(
        "Предмет / категория",
        ["Общее", "Информатика", "Математика", "Физика", "Русский язык"],
    )
    uploaded_files = st.file_uploader(
        "Выберите один или несколько PDF-файлов",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Индексировать в базу", type="primary"):
        for file in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(file.getbuffer())
                tmp_path = tmp.name

            with st.spinner(f"Обработка «{file.name}»..."):
                chunks_count = engine.index_pdf(tmp_path, title=file.name, subject=subject_input)
            os.remove(tmp_path)

            if chunks_count > 0:
                st.success(f"«{file.name}»: проиндексировано {chunks_count} фрагментов.")
            else:
                st.warning(f"«{file.name}»: текстовый слой не найден.")

    st.divider()
    st.header("2. Библиотека документов")
    docs = engine.db.get_documents()
    if not docs:
        st.info("База знаний пока пуста.")
    else:
        for doc_id, title, subj, pages in docs:
            col1, col2 = st.columns([4, 1])
            col1.markdown(f"**{title}** ({subj}, {pages} стр.)")
            if col2.button("🗑️", key=f"del_{doc_id}", help="Удалить документ"):
                engine.db.delete_document(doc_id)
                st.rerun()

col_search, col_filter, col_k = st.columns([4, 2, 1])
with col_search:
    query = st.text_input(
        "Введите вопрос, определение или тему своими словами:",
        placeholder="Например: Как работает бинарный поиск или что такое динамическое программирование?",
    )
with col_filter:
    filter_subject = st.selectbox(
        "Поиск по разделу",
        ["Общее", "Информатика", "Математика", "Физика", "Русский язык"],
        help="Выбор «Общее» ищет сразу по всем загруженным документам.",
    )
with col_k:
    top_k = st.number_input("Ответов", min_value=1, max_value=10, value=3)

if query:
    tab_local, tab_web = st.tabs(["📖 Из ваших учебников (полный текст)", "🌐 Статьи из Википедии"])

    with tab_local:
        matches = engine.search(query=query, top_k=int(top_k), subject_filter=filter_subject)
        if not matches:
            st.warning("В локальной базе ничего не найдено. Загрузите PDF в панели слева.")
        else:
            for idx, item in enumerate(matches, start=1):
                with st.container(border=True):
                    st.markdown(
                        f"### #{idx}. {item.doc_title} — Страница {item.page_num} "
                        f"*(раздел: {item.subject}, совпадение: {item.score:.2f})*"
                    )
                    st.write(item.content)
                    if item.full_page_text:
                        with st.expander("📄 Открыть весь текст этой страницы целиком (как статью)"):
                            st.write(item.full_page_text)

    with tab_web:
        with st.spinner("Загрузка статей из Википедии..."):
            web_hits = engine.search_web(query, max_results=3)
        for hit in web_hits:
            with st.container(border=True):
                title = hit.get("title", "Без названия")
                url = hit.get("href", "")
                body = hit.get("body", "")
                if url:
                    st.markdown(f"### [{title}]({url})")
                else:
                    st.markdown(f"### {title}")
                st.write(body)
