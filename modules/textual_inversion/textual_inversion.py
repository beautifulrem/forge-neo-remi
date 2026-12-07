"""Compatibility shim: canonical textual-inversion loader lives in ``backend.text_processing.textual_inversion``."""

from backend.text_processing.textual_inversion import (
    DirWithTextualInversionEmbeddings,
    Embedding,
    EmbeddingDatabase as _BaseEmbeddingDatabase,
    create_embedding_from_data as _create_embedding_from_data,
)


def create_embedding_from_data(data, name, filename="unknown embedding file", filepath=None):
    return _create_embedding_from_data(data, name, filename=filename, filepath=filepath, compute_hash=True)


class EmbeddingDatabase(_BaseEmbeddingDatabase):
    def __init__(self, tokenizer=None, expected_shape=-1):
        super().__init__(tokenizer=tokenizer, expected_shape=expected_shape, hash_embeddings=True)

    def register_embedding_by_name(self, embedding, model, name=None):
        if name is None and isinstance(model, str):
            name = model
        return super().register_embedding_by_name(embedding, name)

    def load_textual_inversion_embeddings(self, force_reload=False, sync_with_sd_model=True):
        return super().load_textual_inversion_embeddings(force_reload=force_reload, sync_with_sd_model=sync_with_sd_model)


__all__ = ["DirWithTextualInversionEmbeddings", "Embedding", "EmbeddingDatabase", "create_embedding_from_data"]
