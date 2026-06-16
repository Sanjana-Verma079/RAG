from typing import List, Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np

from src.data_loader import load_all_documents


class EmbeddingPipeline:

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.model = SentenceTransformer(model_name)

        print(f"[INFO] Loaded embedding model: {model_name}")

    def chunk_documents(self, documents: List[Any]) -> List[Any]:
        """
        Split documents into smaller chunks.
        """

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )

        chunks = splitter.split_documents(documents)

        print(f"[INFO] Created {len(chunks)} chunks")

        return chunks

    def embed_chunks(self, chunks: List[Any]):
        """
        Generate embeddings for all chunks.
        """

        texts = [chunk.page_content for chunk in chunks]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

        print(f"[INFO] Generated embeddings shape: {embeddings.shape}")

        return embeddings

    def process_documents(self, data_dir: str = "data"):
        """
        Complete embedding pipeline.
        """

        documents = load_all_documents(data_dir)

        chunks = self.chunk_documents(documents)

        embeddings = self.embed_chunks(chunks)

        return chunks, embeddings