"""Live end-to-end tests for rag_pipeline_reference.

Tests in this package are marked ``@pytest.mark.live`` and are gated by the
``RAG_RUN_LIVE_TESTS=1`` environment variable. They contact real AWS Bedrock
and therefore require AWS credentials and model access.
"""
