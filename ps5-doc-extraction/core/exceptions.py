"""Domain-specific exceptions mapped to HTTP status codes in the API layer."""


class ExtractionBaseError(Exception):
    """Base exception for document extraction errors."""


class UnsupportedFileTypeError(ExtractionBaseError):
    """Raised when an uploaded file is not a supported PDF (HTTP 415)."""


class FileTooLargeError(ExtractionBaseError):
    """Raised when an uploaded file exceeds MAX_UPLOAD_BYTES (HTTP 413)."""


class InvalidPDFError(ExtractionBaseError):
    """Raised when a PDF is empty, corrupted, or password-protected (HTTP 422)."""


class ScannedPDFError(ExtractionBaseError):
    """Raised when a PDF has too little extractable text and OCR is disabled/unavailable (HTTP 422)."""


class LLMExtractionError(ExtractionBaseError):
    """Raised when the LLM backend fails after retries or returns unparseable output (HTTP 502)."""
