"""
RAG chain: retrieval + generation with conversation history.

Key features:
- Score threshold — returns "I don't know" if similarity is too low
- Source attribution — every answer includes file name + page number
- Conversation memory — remembers previous turns in the session

Built with modern LangChain LCEL + OpenRouter (free models).
"""

from typing import List, Tuple

from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS

SIMILARITY_THRESHOLD = 0.0
TOP_K = 4
MEMORY_WINDOW = 6

# openrouter бесплатные модели
OR_MODEL = "openrouter/auto"
OR_BASE_URL = "https://openrouter.ai/api/v1"


class RAGChain:
    def __init__(self, vectorstore: FAISS):
        self.retriever = vectorstore.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k": TOP_K,
                "score_threshold": SIMILARITY_THRESHOLD,
            },
        )

        import os
        self.llm = ChatOpenAI(
            model=OR_MODEL,
            openai_api_key=os.environ["OPENROUTER_API_KEY"],
            openai_api_base=OR_BASE_URL,
            temperature=0.2,
        )
        self.chat_history: List = []

        self._prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=(
                "You are a helpful assistant that answers questions based on the provided document excerpts. "
                "If the context does not contain enough information to answer, say so clearly. "
                "Always be concise and accurate."
            )),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", (
                "Context from documents:\n{context}\n\n"
                "Question: {question}"
            )),
        ])

        self._chain = (
            RunnablePassthrough()
            | self._prompt
            | self.llm
            | StrOutputParser()
        )

    def invoke(self, question: str) -> Tuple[str, List[Document]]:
        sources = self.retriever.invoke(question)
        context = "\n\n".join(doc.page_content for doc in sources) if sources else ""

        trimmed_history = self.chat_history[-(MEMORY_WINDOW * 2):]

        answer = self._chain.invoke({
            "context": context,
            "question": question,
            "chat_history": trimmed_history,
        })

        if not sources:
            answer = (
                "I couldn't find relevant information in the uploaded documents. "
                "Try rephrasing your question or upload more relevant files."
            )

        self.chat_history.append(HumanMessage(content=question))
        self.chat_history.append(AIMessage(content=answer))

        return answer, sources

    def clear_memory(self):
        self.chat_history = []


def build_rag_chain(vectorstore: FAISS) -> RAGChain:
    return RAGChain(vectorstore)


def ask(chain: RAGChain, question: str) -> Tuple[str, List[Document]]:
    return chain.invoke(question)


def format_sources(sources: List[Document]) -> str:
    """Format source documents into a readable string for display."""
    if not sources:
        return ""

    seen = set()
    lines = ["**Sources:**"]

    for doc in sources:
        meta = doc.metadata
        source_file = meta.get("source_file", "unknown")
        page = meta.get("page")

        key = (source_file, page)
        if key in seen:
            continue
        seen.add(key)

        page_str = f", page {page + 1}" if page is not None else ""
        lines.append(f"- `{source_file}`{page_str}")

    return "\n".join(lines)
