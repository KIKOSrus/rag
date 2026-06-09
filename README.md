# 🤖 RAG Чатбот

Можно задать вопросы своим документам используя **LangChain + OpenAI + FAISS**.


![Python](https://img.shields.io/badge/python-3.10+-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.2-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38-red)

---

## Возможности

- **PDF и TXT** — загрузка нескольких файлов одновременно
- **Порог схожести** — если релевантных кусков нет, бот честно говорит "не знаю" вместо бреда
- **Источники** — каждый ответ показывает из какого файла взята информация
- **Память диалога** — помнит последние 6 реплик разговора

---

## Структура проекта

```
rag-chatbot/
├── src/
│   ├── loader.py         # загрузка PDF/TXT + нарезка на чанки
│   ├── vectorstore.py    # построение и загрузка FAISS индекса
│   ├── rag.py            # RAG цепочка
│   ├── ingest.py         # CLI
├── app/
│   └── dashboard.py      # Streamlit
├── data/                 
├── models/               # FAISS индекс
├── .env.example
└── requirements.txt
```

---

## Как запустить

```bash
pip install -r requirements.txt
# открой .env и вставь: OPENROUTER_API_KEY=sk-or-xxxxxxxxxxxxxxxxxxx

streamlit run app/dashboard.py
```

Загрузи PDF в сайдбаре → нажми **Index documents** → задавай вопросы.


## Как это работает

```
PDF / TXT
   ↓
Нарезка на чанки (800 токенов, перекрытие 150)
   ↓
Эмбеддинги (OpenAI text-embedding-ada-002)
   ↓
FAISS индекс (сохраняется на диск)

Вопрос пользователя
   ↓
Эмбеддинг вопроса
   ↓
Поиск похожих чанков (top-4, порог схожести)
   ↓
LLM через OpenRouter (вопрос + чанки + история чата)
   ↓
Ответ + ссылки на источники (файл + страница)
```

---

## Стек

`langchain` · `langchain-openai` · `faiss-cpu` · `streamlit` · `pypdf` · `python-dotenv`
