"""LLM provider clients with retry/timeout and grounded RAG generation logic."""

from __future__ import annotations

import json
import logging
import re
import time
from abc import ABC, abstractmethod

import httpx

from config import Settings
from models import ChatMessage, RetrievedChunk

logger = logging.getLogger(__name__)

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "what", "which", "who", "whom", "when", "where",
    "why", "how", "can", "could", "would", "should", "will", "in", "on",
    "at", "to", "for", "of", "with", "by", "from", "about", "into", "it",
    "its", "they", "them", "their", "this", "that", "these", "those", "and",
    "or", "but", "if", "not", "no", "yes", "my", "our", "your", "i", "we",
    "you", "many", "much", "have", "has", "had", "get", "does", "there",
}


class LLMServiceError(Exception):
    """Raised when the LLM backend fails after retries or times out."""


class BaseLLMClient(ABC):
    """Abstract base class for LLM chat completion clients."""

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a text response given system and user prompts."""


class OllamaLLMClient(BaseLLMClient):
    """Local Ollama chat API client with timeout and retry."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        last_exc: Exception | None = None
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {"temperature": 0.1},
        }
        with httpx.Client(timeout=self.timeout) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    resp = client.post(f"{self.base_url}/api/chat", json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    content = (data.get("message") or {}).get("content", "")
                    if not content:
                        raise LLMServiceError(f"Empty response from Ollama: {data}")
                    return str(content).strip()
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        "Ollama chat attempt %d/%d failed: %s",
                        attempt + 1,
                        self.max_retries + 1,
                        exc,
                    )
        raise LLMServiceError(f"Ollama LLM failed after retries: {last_exc}") from last_exc


class GeminiLLMClient(BaseLLMClient):
    """Google Gemini free-tier REST API client with timeout and retry."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
        timeout: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise LLMServiceError(
                "GEMINI_API_KEY is required when LLM_PROVIDER=gemini."
            )
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        headers = {"x-goog-api-key": self.api_key}
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.1},
        }
        last_exc: Exception | None = None
        with httpx.Client(timeout=self.timeout) as client:
            for attempt in range(self.max_retries + 2):
                try:
                    resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code == 429:
                        wait_s = float(resp.headers.get("retry-after", 4.0 * (attempt + 1)))
                        logger.warning(
                            "Groq HTTP 429 rate limit; sleeping %.1fs before retry",
                            wait_s,
                        )
                        time.sleep(min(wait_s, 20.0))
                        resp.raise_for_status()
                    if resp.status_code >= 400:
                        logger.warning(
                            "Groq HTTP %d response body: %s",
                            resp.status_code,
                            resp.text[:500],
                        )
                    resp.raise_for_status()
                    data = resp.json()
                    candidates = data.get("candidates") or []
                    parts = (candidates[0].get("content") or {}).get("parts") or []
                    text = parts[0].get("text", "")
                    if not text:
                        raise LLMServiceError(f"Empty response from Gemini: {data}")
                    return str(text).strip()
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        "Gemini attempt %d/%d failed: %s",
                        attempt + 1,
                        self.max_retries + 1,
                        exc,
                    )
        raise LLMServiceError(f"Gemini LLM failed after retries: {last_exc}") from last_exc


class GroqLLMClient(BaseLLMClient):
    """Groq free-tier OpenAI-compatible chat completions client."""

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.1-8b-instant",
        timeout: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise LLMServiceError("GROQ_API_KEY is required when LLM_PROVIDER=groq.")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        last_exc: Exception | None = None
        with httpx.Client(timeout=self.timeout) as client:
            for attempt in range(self.max_retries + 2):
                try:
                    resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code == 429:
                        wait_s = float(resp.headers.get("retry-after", 4.0 * (attempt + 1)))
                        logger.warning(
                            "Groq HTTP 429 rate limit; sleeping %.1fs before retry",
                            wait_s,
                        )
                        time.sleep(min(wait_s, 20.0))
                        resp.raise_for_status()
                    if resp.status_code >= 400:
                        logger.warning(
                            "Groq HTTP %d response body: %s",
                            resp.status_code,
                            resp.text[:500],
                        )
                    resp.raise_for_status()
                    choices = resp.json().get("choices") or []
                    text = (choices[0].get("message") or {}).get("content", "")
                    if not text:
                        raise LLMServiceError("Empty response from Groq.")
                    return str(text).strip()
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        "Groq attempt %d/%d failed: %s",
                        attempt + 1,
                        self.max_retries + 1,
                        exc,
                    )
        raise LLMServiceError(f"Groq LLM failed after retries: {last_exc}") from last_exc


class MockLLMClient(BaseLLMClient):
    """Deterministic offline LLM client for unit tests and MOCK_LLM=1 mode."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        # 1. Query rewriting
        if "REWRITE_TASK" in system_prompt:
            return self._mock_rewrite(user_prompt)
        # 2. Sufficiency check
        if "SUFFICIENCY_TASK" in system_prompt:
            return self._mock_sufficiency(user_prompt)
        # 3. Grounded answer generation
        return self._mock_answer(user_prompt)

    def _content_tokens(self, text: str) -> set[str]:
        return {
            t for t in re.findall(r"[a-z0-9]+", text.lower())
            if t not in STOPWORDS and len(t) > 2
        }

    def _mock_rewrite(self, user_prompt: str) -> str:
        history_match = re.search(
            r"Conversation:\n(.*?)\n\nFollow-up question:\n(.*)",
            user_prompt,
            re.DOTALL,
        )
        if not history_match:
            return user_prompt.strip()
        history_text = history_match.group(1).strip()
        followup = history_match.group(2).strip()
        user_lines = [
            line.replace("user:", "").strip()
            for line in history_text.splitlines()
            if line.lower().startswith("user:")
        ]
        if not user_lines:
            return followup
        prev_topic_words = [
            w for w in re.findall(r"[A-Za-z0-9-]+", user_lines[-1])
            if w.lower() not in STOPWORDS
        ]
        context_hint = " ".join(prev_topic_words[:5])
        return f"{followup} (regarding {context_hint})" if context_hint else followup

    def _parse_context_and_question(self, user_prompt: str) -> tuple[str, list[dict]]:
        q_match = re.search(r"Question:\s*(.*?)\n\nContext:\n(.*)", user_prompt, re.DOTALL)
        if not q_match:
            return user_prompt, []
        question = q_match.group(1).strip()
        ctx_raw = q_match.group(2).strip()
        chunks: list[dict] = []
        for block in ctx_raw.split("\n---\n"):
            header_match = re.match(r"\[Source:\s*(.*?),\s*Page:\s*(\d+)\]\n(.*)", block.strip(), re.DOTALL)
            if header_match:
                chunks.append(
                    {
                        "source": header_match.group(1).strip(),
                        "page": int(header_match.group(2)),
                        "text": header_match.group(3).strip(),
                    }
                )
        return question, chunks

    def _mock_sufficiency(self, user_prompt: str) -> str:
        question, chunks = self._parse_context_and_question(user_prompt)
        q_tokens = self._content_tokens(question)
        if not chunks or not q_tokens:
            return json.dumps({"sufficient": False, "reason": "No matching context."})
        best_overlap = 0
        for ch in chunks:
            c_tokens = self._content_tokens(ch["text"])
            best_overlap = max(best_overlap, len(q_tokens & c_tokens))
        ratio = best_overlap / max(1, len(q_tokens))
        sufficient = best_overlap >= 2 and ratio >= 0.45
        reason = (
            "Context contains relevant keywords."
            if sufficient
            else "Retrieved chunks do not address the question."
        )
        return json.dumps({"sufficient": sufficient, "reason": reason})

    def _mock_answer(self, user_prompt: str) -> str:
        question, chunks = self._parse_context_and_question(user_prompt)
        if not chunks:
            return json.dumps(
                {
                    "answer": "I could not find relevant information in the uploaded documents.",
                    "conflict_detected": False,
                }
            )

        q_tokens = self._content_tokens(question)
        scored_sentences: list[tuple[int, str, str, int]] = []
        per_source_numbers: dict[str, set[str]] = {}

        for ch in chunks:
            sentences = re.split(r"(?<=[.!?])\s+", ch["text"])
            for sent in sentences:
                s_tokens = self._content_tokens(sent)
                overlap = len(q_tokens & s_tokens)
                if overlap > 0:
                    scored_sentences.append((overlap, sent.strip(), ch["source"], ch["page"]))
                    nums = set(re.findall(r"\$?\d+(?:\.\d+)?%?", sent))
                    if nums:
                        per_source_numbers.setdefault(ch["source"], set()).update(nums)

        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        best_sent_overlap = scored_sentences[0][0] if scored_sentences else 0
        min_sent_overlap = max(2, best_sent_overlap - 1) if best_sent_overlap >= 2 else 1
        top_sentences = [item for item in scored_sentences if item[0] >= min_sent_overlap]

        # Recompute numeric values only from top topic-matching sentences
        per_source_numbers = {}
        for _, sent, src, _ in top_sentences:
            nums = set(re.findall(r"\$?\d+(?:\.\d+)?%?", sent))
            if nums:
                per_source_numbers.setdefault(src, set()).update(nums)

        # Detect if multiple sources give different numeric values for the same topic
        conflict = False
        if len(per_source_numbers) >= 2:
            num_sets = list(per_source_numbers.values())
            if any(a != b for i, a in enumerate(num_sets) for b in num_sets[i + 1 :]):
                conflict = True

        if not top_sentences:
            top = chunks[0]
            answer = f"{top['text'][:240]} [{top['source']}, p. {top['page']}]"
            return json.dumps({"answer": answer, "conflict_detected": False})

        # Pick top sentences, ensuring multiple sources are represented on conflict
        chosen: list[tuple[str, str, int]] = []
        seen_sources: set[str] = set()
        for _, sent, src, page in top_sentences:
            if len(chosen) < 2 or (conflict and src not in seen_sources):
                chosen.append((sent, src, page))
                seen_sources.add(src)
            if len(chosen) >= 3:
                break

        parts = [f"{sent} [{src}, p. {page}]" for sent, src, page in chosen]
        if conflict and len(seen_sources) >= 2:
            src_list = ", ".join(sorted(seen_sources))
            answer = (
                f"Note: There is conflicting information across sources ({src_list}). "
                + " ".join(parts)
            )
        else:
            answer = " ".join(parts)
        return json.dumps({"answer": answer, "conflict_detected": conflict})


def get_llm_client(settings: Settings) -> BaseLLMClient:
    """Factory returning the configured LLM client."""
    provider = settings.effective_llm_provider
    logger.info("Initializing LLM client provider=%s", provider)
    if provider == "mock":
        return MockLLMClient()
    if provider == "ollama":
        return OllamaLLMClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
    if provider == "gemini":
        return GeminiLLMClient(
            api_key=settings.resolved_gemini_api_key,
            model=settings.gemini_model,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
    if provider == "groq":
        return GroqLLMClient(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
    raise LLMServiceError(f"Unknown LLM provider: {provider}")


def _extract_json_dict(raw: str) -> dict | None:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for ch in chunks:
        blocks.append(f"[Source: {ch.source_file}, Page: {ch.page_number}]\n{ch.text}")
    return "\n---\n".join(blocks)


class RAGGenerator:
    """Coordinates query rewriting, context sufficiency checking, and grounded QA."""

    def __init__(self, llm_client: BaseLLMClient) -> None:
        self.llm = llm_client

    def rewrite_query(self, question: str, history: list[ChatMessage]) -> str:
        """Rewrite a follow-up question into a standalone query using recent history."""
        if not history:
            return question.strip()

        recent = history[-4:]
        conv_text = "\n".join(f"{msg.role}: {msg.content}" for msg in recent)
        system_prompt = (
            "REWRITE_TASK: Rewrite the user's follow-up question into a clear, "
            "standalone search query using the conversation history. "
            "Return ONLY the rewritten query text, with no quotes or explanation."
        )
        user_prompt = f"Conversation:\n{conv_text}\n\nFollow-up question:\n{question}"
        rewritten = self.llm.generate(system_prompt, user_prompt).strip()
        return rewritten or question.strip()

    def check_context_sufficiency(
        self, question: str, chunks: list[RetrievedChunk]
    ) -> tuple[bool, str]:
        """Ask the LLM whether the retrieved context is sufficient to answer."""
        if not chunks:
            return False, "No context chunks were retrieved."

        system_prompt = (
            "SUFFICIENCY_TASK: Decide whether the retrieved context contains enough "
            "factual information to answer the user's question without guessing. "
            "If the context contains conflicting facts across sources (e.g. different numbers "
            "or dates for the same policy), still return sufficient=true so the answerer can "
            "report the conflict and cite both sources. "
            'Respond ONLY with JSON: {"sufficient": true or false, "reason": "short reason"}.'
        )
        user_prompt = f"Question: {question}\n\nContext:\n{_format_context(chunks)}"
        raw = self.llm.generate(system_prompt, user_prompt)
        parsed = _extract_json_dict(raw)
        if parsed is not None and "sufficient" in parsed:
            return bool(parsed["sufficient"]), str(parsed.get("reason", ""))

        # Safe fallback if LLM did not return valid JSON
        lowered = raw.lower()
        if "false" in lowered or "insufficient" in lowered or "not enough" in lowered:
            return False, raw
        return True, "Context deemed sufficient."

    def generate_grounded_answer(
        self, question: str, chunks: list[RetrievedChunk]
    ) -> tuple[str, bool]:
        """Generate an answer strictly from retrieved chunks, flagging any conflicts."""
        system_prompt = (
            "You are a strict document Q&A assistant. Answer ONLY using the provided Context.\n"
            "Rules:\n"
            "1. Do not use outside knowledge or invent facts.\n"
            "2. Cite every claim inline using [filename, p. N].\n"
            "3. If two sources in the Context state conflicting facts (e.g. different numbers, "
            "dates, or rules), explicitly state that the sources conflict, present both values, "
            "and cite both sources instead of silently picking one.\n"
            '4. Respond ONLY with JSON: {"answer": "...", "conflict_detected": true or false}.'
        )
        user_prompt = f"Question: {question}\n\nContext:\n{_format_context(chunks)}"
        raw = self.llm.generate(system_prompt, user_prompt)
        parsed = _extract_json_dict(raw)
        if parsed is not None and "answer" in parsed:
            return str(parsed["answer"]).strip(), bool(parsed.get("conflict_detected", False))
        return raw.strip(), False
