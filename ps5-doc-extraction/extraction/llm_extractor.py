"""LLM-based structured invoice extraction with Ollama, Gemini free tier, and Mock modes."""

from __future__ import annotations

import json
import logging
import re
import time
from abc import ABC, abstractmethod

import httpx

from core.config import Settings
from core.exceptions import LLMExtractionError

logger = logging.getLogger(__name__)

EXTRACTION_SYSTEM_PROMPT = """You are a strict invoice data extraction engine.
Extract ONLY facts explicitly present in the provided invoice text.
Rules:
1. Never guess, infer, or calculate missing values. If a field is not explicitly present, set {"value": null, "found": false, "confidence": 0.0, "source_text": null}.
2. For every found field, include "source_text" with the exact verbatim substring from the document.
3. Return ONLY valid JSON matching this exact structure:
{
  "invoice_number": {"value": str|null, "found": bool, "confidence": float, "source_text": str|null},
  "invoice_date": {"value": str|null, "found": bool, "confidence": float, "source_text": str|null},
  "due_date": {"value": str|null, "found": bool, "confidence": float, "source_text": str|null},
  "vendor_name": {"value": str|null, "found": bool, "confidence": float, "source_text": str|null},
  "buyer_name": {"value": str|null, "found": bool, "confidence": float, "source_text": str|null},
  "currency": {"value": str|null, "found": bool, "confidence": float, "source_text": str|null},
  "subtotal": {"value": float|null, "found": bool, "confidence": float, "source_text": str|null},
  "tax": {"value": float|null, "found": bool, "confidence": float, "source_text": str|null},
  "total": {"value": float|null, "found": bool, "confidence": float, "source_text": str|null},
  "line_items": [
    {
      "description": {"value": str|null, "found": bool, "confidence": float, "source_text": str|null},
      "quantity": {"value": float|null, "found": bool, "confidence": float, "source_text": str|null},
      "unit_price": {"value": float|null, "found": bool, "confidence": float, "source_text": str|null},
      "amount": {"value": float|null, "found": bool, "confidence": float, "source_text": str|null}
    }
  ]
}"""


class BaseInvoiceLLM(ABC):
    """Interface for structured invoice extraction backends."""

    @abstractmethod
    def extract_invoice_json(self, document_text: str) -> dict:
        """Return a raw dict matching InvoiceData schema."""


def _parse_json_response(raw: str) -> dict:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                pass
    raise LLMExtractionError("LLM returned invalid JSON for invoice extraction.")


class OllamaInvoiceLLM(BaseInvoiceLLM):
    """Local Ollama JSON-mode invoice extractor."""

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

    def extract_invoice_json(self, document_text: str) -> dict:
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "messages": [
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": f"Invoice text:\n{document_text}"},
            ],
            "options": {"temperature": 0.0},
        }
        last_exc: Exception | None = None
        with httpx.Client(timeout=self.timeout) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    resp = client.post(f"{self.base_url}/api/chat", json=payload)
                    resp.raise_for_status()
                    content = (resp.json().get("message") or {}).get("content", "")
                    if not content:
                        raise LLMExtractionError("Empty response from Ollama.")
                    return _parse_json_response(str(content))
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        "Ollama extraction attempt failed",
                        extra={"extra_data": {"attempt": attempt + 1, "error": str(exc)}},
                    )
        raise LLMExtractionError(f"Ollama extraction failed after retries: {last_exc}") from last_exc


class GeminiInvoiceLLM(BaseInvoiceLLM):
    """Google Gemini free-tier JSON-mode invoice extractor."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
        timeout: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise LLMExtractionError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    def extract_invoice_json(self, document_text: str) -> dict:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        headers = {"x-goog-api-key": self.api_key}
        payload = {
            "system_instruction": {"parts": [{"text": EXTRACTION_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": f"Invoice text:\n{document_text}"}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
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
                    candidates = resp.json().get("candidates") or []
                    parts = (candidates[0].get("content") or {}).get("parts") or []
                    text = parts[0].get("text", "")
                    if not text:
                        raise LLMExtractionError("Empty response from Gemini.")
                    return _parse_json_response(str(text))
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        "Gemini extraction attempt failed",
                        extra={"extra_data": {"attempt": attempt + 1, "error": str(exc)}},
                    )
        raise LLMExtractionError(f"Gemini extraction failed after retries: {last_exc}") from last_exc


class GroqInvoiceLLM(BaseInvoiceLLM):
    """Groq free-tier OpenAI-compatible JSON-mode invoice extractor."""

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.1-8b-instant",
        timeout: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise LLMExtractionError("GROQ_API_KEY is required when LLM_PROVIDER=groq.")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    def extract_invoice_json(self, document_text: str) -> dict:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": f"Invoice text:\n{document_text}"},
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
                        raise LLMExtractionError("Empty response from Groq.")
                    return _parse_json_response(str(text))
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        "Groq extraction attempt failed",
                        extra={"extra_data": {"attempt": attempt + 1, "error": str(exc)}},
                    )
        raise LLMExtractionError(f"Groq extraction failed after retries: {last_exc}") from last_exc


class MockInvoiceLLM(BaseInvoiceLLM):
    """Deterministic offline invoice extractor for MOCK_LLM=1 and unit tests."""

    @staticmethod
    def _missing() -> dict:
        return {"value": None, "found": False, "confidence": 0.0, "source_text": None}

    @staticmethod
    def _found(value: object, source_text: str, confidence: float = 0.95) -> dict:
        return {
            "value": value,
            "found": True,
            "confidence": confidence,
            "source_text": source_text.strip(),
        }

    @staticmethod
    def _parse_money(raw: str) -> float:
        return float(raw.replace(",", "").strip())

    def extract_invoice_json(self, document_text: str) -> dict:
        result: dict = {
            "invoice_number": self._missing(),
            "invoice_date": self._missing(),
            "due_date": self._missing(),
            "vendor_name": self._missing(),
            "buyer_name": self._missing(),
            "currency": self._missing(),
            "subtotal": self._missing(),
            "tax": self._missing(),
            "total": self._missing(),
            "line_items": [],
        }

        # Invoice Number
        inv_match = re.search(
            r"(?:Invoice\s*(?:No\.?|Number|#)|Inv\s*#)\s*:?\s*([A-Z0-9-]+)",
            document_text,
            re.IGNORECASE,
        )
        if inv_match:
            result["invoice_number"] = self._found(inv_match.group(1), inv_match.group(0))

        # Invoice Date
        date_match = re.search(
            r"(?:Invoice\s*Date|Issue\s*Date|Issued|Date)\s*:?\s*(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|[A-Za-z]{3,9}\s+\d{1,2},\s+\d{4})",
            document_text,
            re.IGNORECASE,
        )
        if date_match:
            result["invoice_date"] = self._found(date_match.group(1), date_match.group(0))

        # Due Date
        due_match = re.search(
            r"(?:Due\s*Date|Payment\s*Due)\s*:?\s*(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|[A-Za-z]{3,9}\s+\d{1,2},\s+\d{4})",
            document_text,
            re.IGNORECASE,
        )
        if due_match:
            result["due_date"] = self._found(due_match.group(1), due_match.group(0))

        # Vendor Name
        vendor_match = re.search(
            r"(?:Vendor|From|Supplier|Issued\s*By)\s*:?\s*([A-Za-z0-9 &.,'-]+?)(?:\s{2,}|\n|$)",
            document_text,
            re.IGNORECASE,
        )
        if vendor_match:
            result["vendor_name"] = self._found(vendor_match.group(1).strip(), vendor_match.group(0))

        # Buyer Name
        buyer_match = re.search(
            r"(?:Bill\s*To|Buyer|Client|Customer)\s*:?\s*([A-Za-z0-9 &.,'-]+?)(?:\s{2,}|\n|$)",
            document_text,
            re.IGNORECASE,
        )
        if buyer_match:
            result["buyer_name"] = self._found(buyer_match.group(1).strip(), buyer_match.group(0))

        # Currency
        curr_match = re.search(r"\b(USD|EUR|GBP|INR|CAD|AUD)\b", document_text)
        if curr_match:
            result["currency"] = self._found(curr_match.group(1), curr_match.group(0))
        else:
            sym_match = re.search(r"([$€£₹])", document_text)
            if sym_match:
                sym_map = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR"}
                result["currency"] = self._found(sym_map[sym_match.group(1)], sym_match.group(1))

        # Subtotal, Tax, Total
        sub_match = re.search(
            r"Subtotal\s*:?\s*(?:USD|EUR|GBP|INR|[$€£₹])?\s*([\d,]+\.\d{2})",
            document_text,
            re.IGNORECASE,
        )
        if sub_match:
            result["subtotal"] = self._found(self._parse_money(sub_match.group(1)), sub_match.group(0))

        tax_match = re.search(
            r"(?:Tax|VAT|GST)(?:\s*\([^)]+\))?\s*:?\s*(?:USD|EUR|GBP|INR|[$€£₹])?\s*([\d,]+\.\d{2})",
            document_text,
            re.IGNORECASE,
        )
        if tax_match:
            result["tax"] = self._found(self._parse_money(tax_match.group(1)), tax_match.group(0))

        tot_match = re.search(
            r"\b(?:Grand\s*Total|Total\s*Due|Amount\s*Due|Total)\b\s*:?\s*(?:USD|EUR|GBP|INR|[$€£₹])?\s*([\d,]+\.\d{2})",
            document_text,
            re.IGNORECASE,
        )
        if tot_match:
            result["total"] = self._found(self._parse_money(tot_match.group(1)), tot_match.group(0))

        # Line items: match lines with description + qty + unit_price + amount
        line_pattern = re.compile(
            r"^\s*([A-Za-z][A-Za-z0-9 &/(),.-]{2,}?)\s+(\d+(?:\.\d+)?)\s+(?:[$€£₹])?([\d,]+\.\d{2})\s+(?:[$€£₹])?([\d,]+\.\d{2})\s*$",
            re.MULTILINE,
        )
        for m in line_pattern.finditer(document_text):
            line_src = m.group(0).strip()
            result["line_items"].append(
                {
                    "description": self._found(m.group(1).strip(), line_src),
                    "quantity": self._found(float(m.group(2)), line_src),
                    "unit_price": self._found(self._parse_money(m.group(3)), line_src),
                    "amount": self._found(self._parse_money(m.group(4)), line_src),
                }
            )

        return result


def get_invoice_llm(settings: Settings) -> BaseInvoiceLLM:
    """Factory returning the configured invoice extraction LLM."""
    provider = settings.effective_llm_provider
    if provider == "mock":
        return MockInvoiceLLM()
    if provider == "ollama":
        return OllamaInvoiceLLM(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
    if provider == "gemini":
        return GeminiInvoiceLLM(
            api_key=settings.resolved_gemini_api_key,
            model=settings.gemini_model,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
    if provider == "groq":
        return GroqInvoiceLLM(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
    raise LLMExtractionError(f"Unknown LLM provider: {provider}")
