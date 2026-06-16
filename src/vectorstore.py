import os
import faiss
import numpy as np
import pickle

from typing import List, Any
from sentence_transformers import SentenceTransformer

from src.embedding import EmbeddingPipeline


class FaissVectorStore:

    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):

        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)

        self.index = None
        self.metadata = []

        self.embedding_model = embedding_model
        self.model = SentenceTransformer(embedding_model)

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        print(f"[INFO] Loaded embedding model: {embedding_model}")

    def build_from_documents(self, documents: List[Any]):

        print(
            f"[INFO] Building vector store from {len(documents)} raw documents..."
        )

        emb_pipe = EmbeddingPipeline(
            model_name=self.embedding_model,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        chunks = emb_pipe.chunk_documents(documents)

        embeddings = emb_pipe.embed_chunks(chunks)

        metadatas = []

        for chunk in chunks:
            metadatas.append(
                {
                    "text": chunk.page_content,
                    "metadata": chunk.metadata,
                }
            )

        self.add_embeddings(
            np.array(embeddings).astype("float32"),
            metadatas,
        )

        self.save()

        print(
            f"[INFO] Vector store built and saved to {self.persist_dir}"
        )

    def add_embeddings(
        self,
        embeddings: np.ndarray,
        metadatas: List[Any] = None,
    ):

        dim = embeddings.shape[1]

        if self.index is None:
            self.index = faiss.IndexFlatL2(dim)

        self.index.add(embeddings)

        if metadatas is not None:
            self.metadata.extend(metadatas)

        print(
            f"[INFO] Added {len(embeddings)} embeddings"
        )

    def save(self):

        faiss.write_index(
            self.index,
            os.path.join(
                self.persist_dir,
                "index.faiss",
            ),
        )

        with open(
            os.path.join(
                self.persist_dir,
                "metadata.pkl",
            ),
            "wb",
        ) as f:

            pickle.dump(self.metadata, f)

        print("[INFO] Vector store saved successfully")

    def load(self):

        index_path = os.path.join(
            self.persist_dir,
            "index.faiss",
        )

        metadata_path = os.path.join(
            self.persist_dir,
            "metadata.pkl",
        )

        self.index = faiss.read_index(index_path)

        with open(metadata_path, "rb") as f:
            self.metadata = pickle.load(f)

        print("[INFO] Vector store loaded successfully")

    def query(
        self,
        query: str,
        top_k: int = 5,
    ):

        print(f"[INFO] Searching for: {query}")

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
        ).astype("float32")

        distances, indices = self.index.search(
            query_embedding,
            top_k,
        )

        results = []

        for idx, distance in zip(
            indices[0],
            distances[0],
        ):

            if idx < len(self.metadata):

                results.append(
                    {
                        "text": self.metadata[idx]["text"],
                        "metadata": self.metadata[idx]["metadata"],
                        "score": float(distance),
                    }
                )

        return results