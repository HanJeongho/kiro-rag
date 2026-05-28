"""Default :class:`Generator` implementation backed by Bedrock Converse + Claude.

This module is one of only two places in the package permitted to import
``boto3`` / ``botocore`` (the other is the default Embedder).  All other
modules talk to the generator through the ``Generator`` Protocol defined in
:mod:`rag_pipeline_reference.protocols`.

What the generator does
-----------------------
1. Accepts a question string and a sequence of ``ChunkMatch`` objects that
   the Retriever returned.
2. If ``matches`` is empty, returns a canned :class:`Answer` without calling
   Bedrock — Requirement 7.6.
3. Otherwise composes a single-user-message prompt that labels every
   retrieved passage with ``[source=<path> chunk_id=<id>]``, invokes the
   Bedrock Runtime ``Converse`` API with a fixed system instruction directing
   the model to answer only from the supplied passages (Requirement 7.3,
   7.4), and returns an :class:`Answer` carrying the generated text plus one
   :class:`SourceReference` per input match in input order (Requirement 7.5).

Retry policy
------------
Throttling errors use full-jitter exponential backoff with a base of
``1.0`` second and a cap of ``30.0`` seconds, for a maximum of 4 attempts
(Requirement 7.7).  Any non-throttling ``ClientError`` and any
retry-budget-exhausted throttling error is re-raised as
:class:`~rag_pipeline_reference.errors.GenerateError` carrying the Bedrock
error code (Requirement 7.7, 7.8).  The generator does NOT enforce a
prompt-size budget — Requirement 7.9 places that responsibility on the
Retriever's ``top_k``.
"""

from __future__ import annotations

import random
import time
from typing import Sequence

import boto3
import botocore.exceptions

from ..config import resolve_region
from ..errors import GenerateError
from ..models import Answer, ChunkMatch, SourceReference


# Bedrock error codes that warrant a retry with exponential backoff.  Any
# other ``ClientError`` code short-circuits straight to :class:`GenerateError`.
_THROTTLE_CODES = frozenset(
    {
        "ThrottlingException",
        "TooManyRequestsException",
        "ProvisionedThroughputExceededException",
        "ServiceUnavailableException",
    }
)


class BedrockClaudeConverseGenerator:
    """Invoke Bedrock Runtime ``Converse`` with Claude Sonnet 4.5.

    Args:
        region: Explicit AWS region for the Bedrock Runtime client. When
            ``None``, :func:`resolve_region` falls back to the ``AWS_REGION``
            environment variable and raises :class:`RegionNotResolvedError`
            when neither source is set.
        model_id: Bedrock model id. Exposed as a constructor parameter so a
            cross-region inference profile id (e.g.
            ``us.anthropic.claude-sonnet-4-5-20250929-v1:0``) is selectable
            without code changes (Requirement 7.2). Defaults to
            ``anthropic.claude-sonnet-4-5-20250929-v1:0``.
        max_tokens: ``inferenceConfig.maxTokens`` for the Converse call.
        temperature: ``inferenceConfig.temperature`` for the Converse call.
            Defaults to ``0.0`` to keep the live end-to-end test repeatable.
        max_attempts: Maximum total Converse attempts including the initial
            call. Defaults to ``4`` so the retry envelope matches
            Requirement 7.7 (initial call + 3 retries).
    """

    DEFAULT_MODEL_ID = "anthropic.claude-sonnet-4-5-20250929-v1:0"
    SYSTEM_PROMPT = (
        "You answer strictly from the passages provided by the user. "
        "If the passages do not contain the answer, say so plainly. "
        "Do not use outside knowledge. Cite passages by chunk id inline."
    )

    def __init__(
        self,
        region: str | None = None,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        max_attempts: int = 4,
    ) -> None:
        self._region = resolve_region(region)
        self._client = boto3.client("bedrock-runtime", region_name=self._region)
        self._model_id = model_id
        self._inference = {"maxTokens": max_tokens, "temperature": temperature}
        self._max_attempts = max_attempts

    def generate(
        self,
        question: str,
        matches: Sequence[ChunkMatch],
    ) -> Answer:
        """Return an :class:`Answer` grounded in ``matches``.

        Args:
            question: The user's question as a plain string.
            matches: The ``ChunkMatch`` sequence returned by the Retriever.

        Returns:
            An :class:`Answer` whose ``text`` is the model's response and
            whose ``sources`` tuple has one :class:`SourceReference` per
            input match in input order (Requirement 7.5). When ``matches``
            is empty, a canned answer is returned without calling Bedrock
            (Requirement 7.6).

        Raises:
            GenerateError: If Converse fails with a non-throttling error or
                if the retry budget is exhausted for throttling errors. The
                error's ``code`` carries the underlying Bedrock error code.
        """
        if not matches:
            return Answer(
                text="No relevant passages were retrieved for this question.",
                sources=(),
            )

        user_text = self._render_prompt(question, matches)
        response = self._retry_throttled(user_text)
        answer_text = response["output"]["message"]["content"][0]["text"]
        sources = tuple(
            SourceReference(
                source_path=m.chunk.source_path,
                chunk_id=m.chunk.id,
            )
            for m in matches
        )
        return Answer(text=answer_text, sources=sources)

    def _render_prompt(
        self,
        question: str,
        matches: Sequence[ChunkMatch],
    ) -> str:
        """Compose the user message for the Converse call.

        Every passage is labeled with its source path and chunk id so both
        labels are observable in the rendered prompt (Requirement 7.3).
        Passages are separated by a blank line for readability.
        """
        parts: list[str] = [f"Question: {question}", "", "Passages:"]
        for m in matches:
            parts.append(
                f"[source={m.chunk.source_path} chunk_id={m.chunk.id}]"
            )
            parts.append(m.chunk.text)
            parts.append("")
        return "\n".join(parts)

    def _retry_throttled(self, user_text: str) -> dict:
        """Invoke Converse, retrying throttling errors with full jitter.

        Backoff schedule: ``sleep(uniform(0, min(30.0, 1.0 * 2 ** (attempt - 1))))``.
        """
        for attempt in range(1, self._max_attempts + 1):
            try:
                return self._client.converse(
                    modelId=self._model_id,
                    messages=[
                        {"role": "user", "content": [{"text": user_text}]}
                    ],
                    system=[{"text": self.SYSTEM_PROMPT}],
                    inferenceConfig=self._inference,
                )
            except botocore.exceptions.ClientError as e:
                error = e.response.get("Error", {})
                code = error.get("Code", "")
                detail = error.get("Message") or str(e)
                if code in _THROTTLE_CODES and attempt < self._max_attempts:
                    delay = min(30.0, 1.0 * (2 ** (attempt - 1)))
                    time.sleep(random.uniform(0.0, delay))
                    continue
                raise GenerateError(
                    code=code,
                    message=f"generation failed: {code}: {detail}",
                ) from e

        # Unreachable: the for-loop either returns, continues, or raises on
        # every iteration. A defensive raise keeps the type checker happy
        # if the control-flow analyzer is conservative about the loop.
        raise GenerateError(
            code="",
            message="generation failed: retry loop exited without a response",
        )
