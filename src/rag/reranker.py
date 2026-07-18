from langchain_core.documents import Document

from src.config import settings


class CrossEncoderReranker:
    """Query-document relevance reranker on top of a local `sentence-transformers` CrossEncoder.

    Compares (query, document) pairs jointly, which is more accurate than
    embedding-similarity search alone at the cost of O(queries * documents)
    inference calls — fine for the small candidate sets this reranks.
    """

    def __init__(self, model_name: str | None = None, device: str | None = None):
        from sentence_transformers import CrossEncoder

        if device is None:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = CrossEncoder(model_name or settings.reranker_model, device=device)

    def rerank(self, query: str, documents: list[str], k: int = 5) -> list[str]:
        if not documents:
            return []
        pairs = [(query, doc) for doc in documents]
        scores = self._model.predict(pairs)
        ranked = sorted(zip(documents, scores), key=lambda item: float(item[1]), reverse=True)
        return [doc for doc, _ in ranked[:k]]

    def rerank_documents(self, query: str, documents: list[Document], k: int = 5) -> list[Document]:
        by_content = {doc.page_content: doc for doc in documents}
        top_texts = self.rerank(query, list(by_content.keys()), k=k)
        return [by_content[text] for text in top_texts]
