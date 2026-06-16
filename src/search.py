import os
from dotenv import load_dotenv

from src.vectorstore import FaissVectorStore
from langchain_groq import ChatGroq

load_dotenv()


class RAGSearch:

    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "llama-3.1-8b-instant",
    ):

        self.vectorstore = FaissVectorStore(
            persist_dir,
            embedding_model,
        )

        faiss_path = os.path.join(
            persist_dir,
            "faiss.index",
        )

        meta_path = os.path.join(
            persist_dir,
            "metadata.pkl",
        )

        if (
            os.path.exists(faiss_path)
            and os.path.exists(meta_path)
        ):

            self.vectorstore.load()

        else:

            from src.data_loader import load_all_documents

            docs = load_all_documents("data")
            self.vectorstore.build_from_documents(docs)

        groq_api_key = os.getenv("GROQ_API_KEY")

        self.llm = ChatGroq(
            groq_api_key=groq_api_key,
            model_name=llm_model,
            temperature=0,
        )

        print(f"[INFO] Groq LLM initialized: {llm_model}")

    def search_and_summarize(
        self,
        query: str,
        top_k: int = 5,
    ):

        results = self.vectorstore.query(
            query=query,
            top_k=top_k,
        )

        context = "\n\n".join(
            [item["text"] for item in results]
        )

        prompt = f"""
You are a helpful AI assistant.

Use the following context to answer the question.

Context:
{context}

Question:
{query}

Answer:
"""

        response = self.llm.invoke(prompt)

        return response.content