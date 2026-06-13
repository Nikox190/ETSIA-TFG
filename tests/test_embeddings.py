from __future__ import annotations

# Pruebas de configuracion, firma y compatibilidad de embeddings.

import unittest

from rag_app.embeddings import ensure_embedding_compatibility, resolve_embedding_spec


class EmbeddingsTests(unittest.TestCase):
    def test_default_sentence_transformer_spec_is_versioned(self) -> None:
        spec = resolve_embedding_spec(provider="sentence_transformer")

        self.assertEqual(spec.provider, "sentence_transformer")
        self.assertTrue(spec.model_name)
        self.assertGreater(spec.dimensions, 0)
        self.assertIn(spec.version, spec.signature)

    def test_compatibility_check_rejects_mixed_signatures(self) -> None:
        spec = resolve_embedding_spec(provider="sentence_transformer", version="v2")

        with self.assertRaises(RuntimeError):
            ensure_embedding_compatibility(
                {"embedding_signature": "sentence_transformer:demo-model:v1"},
                spec,
                context="indice ChromaDB",
            )

    def test_local_hash_spec_can_be_resolved_explicitly(self) -> None:
        spec = resolve_embedding_spec(provider="local_hash")

        self.assertEqual(spec.provider, "local_hash")
        self.assertEqual(spec.dimensions, 256)


if __name__ == "__main__":
    unittest.main()
