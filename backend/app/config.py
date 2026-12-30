import os
import re
from pathlib import Path
from dataclasses import dataclass, field

# Password policy for registration, self-service change and admin reset: length plus at least
# two character classes, so a password that is merely long but all-lowercase is refused.
PASSWORD_MIN_LENGTH = 8
PASSWORD_MAX_LENGTH = 200
_PASSWORD_CLASSES = (re.compile(r'[a-z]'), re.compile(r'[A-Z]'), re.compile(r'[0-9]'), re.compile(r'[^A-Za-z0-9]'))


def password_problem(password, same_as_username=None):
    """Return a public problem description, or None when the password satisfies the policy."""
    if not isinstance(password, str) or len(password) < PASSWORD_MIN_LENGTH:
        return f'Password must be at least {PASSWORD_MIN_LENGTH} characters.'
    if len(password) > PASSWORD_MAX_LENGTH:
        return f'Password must be at most {PASSWORD_MAX_LENGTH} characters.'
    if password != password.strip():
        return 'Password must not begin or end with whitespace.'
    if sum(bool(p.search(password)) for p in _PASSWORD_CLASSES) < 2:
        return 'Password must use at least two of: lowercase, uppercase, digits, symbols.'
    if same_as_username and password.strip().lower() == str(same_as_username).strip().lower():
        return 'Password must not be the same as the username.'
    return None


def password_file(path, value):
    """Read a secret from a file (Docker/Swarm secret) or accept the value itself."""
    if value:
        return value
    if path:
        candidate = Path(path)
        if candidate.is_file():
            return candidate.read_text().rstrip('\r\n')
    return ''


def _env_bool(name, default='false'):
    return os.getenv(name, default).strip().lower() in ('1', 'true', 'yes', 'on')


@dataclass
class Config:
    storage: Path = field(default_factory=lambda: Path(os.getenv('STORAGE_DIR', './data')))
    frontend: Path = field(default_factory=lambda: Path(os.getenv('FRONTEND_DIST', '/app/frontend/dist')))
    llama_chat_url: str = field(default_factory=lambda: os.getenv('LLAMA_CHAT_URL', 'http://llama-chat:8080'))
    llama_embed_url: str = field(default_factory=lambda: os.getenv('LLAMA_EMBED_URL', 'http://llama-embed:8080'))
    llama_decision_url: str = field(default_factory=lambda: os.getenv('LLAMA_DECISION_URL', 'http://llama-decision:8080'))
    llama_api_key: str = field(default_factory=lambda: os.getenv('LLAMA_API_KEY', 'local-llama-cpp'), repr=False)
    chat_model: str = field(default_factory=lambda: os.getenv('CHAT_MODEL', 'gemma-4-12b-it-qat'))
    # EmbeddingGemma-2 emits 768-dimensional normalized vectors. Its vector space is not
    # interchangeable with any other model's, so the table/collection name moves with the model.
    embedding_model: str = field(default_factory=lambda: os.getenv('EMBEDDING_MODEL', 'embeddinggemma-2'))
    decision_model: str = field(default_factory=lambda: os.getenv('DECISION_MODEL', 'vllm-d3-mini'))
    pgvector_dsn: str = field(default_factory=lambda: os.getenv('PGVECTOR_DSN', ''), repr=False)
    collection: str = field(default_factory=lambda: os.getenv('PGVECTOR_COLLECTION', os.getenv('QDRANT_COLLECTION', 'local_rag_embeddinggemma2_v1')))
    max_bytes: int = field(default_factory=lambda: int(os.getenv('MAX_UPLOAD_BYTES', str(int(os.getenv('MAX_UPLOAD_MB', '100')) * 1024 * 1024))))
    max_pages: int = field(default_factory=lambda: int(os.getenv('MAX_PDF_PAGES', '1000')))
    ocr_timeout: int = field(default_factory=lambda: int(os.getenv('OCR_TIMEOUT_SECONDS', '1800')))
    batch_size: int = 8
    chat_context: int = field(default_factory=lambda: int(os.getenv('CHAT_CONTEXT_TOKENS', '16384')))
    # Reasoning models stream a long thinking phase that LangChain does not surface as content.
    # Grounded RAG answers do not need it; set CHAT_REASONING=true to re-enable.
    chat_reasoning: bool = field(default_factory=lambda: _env_bool('CHAT_REASONING', 'false'))
    cosine_floor: float = field(default_factory=lambda: float(os.getenv('COSINE_SCORE_MIN', '0.2')))
    auto_title: bool = field(default_factory=lambda: _env_bool('CHAT_AUTO_TITLE', 'true'))
    title_timeout: float = field(default_factory=lambda: float(os.getenv('CHAT_TITLE_TIMEOUT_SECONDS', '20')))
    backfill_model: bool = field(default_factory=lambda: _env_bool('CHAT_BACKFILL_MODEL', 'true'))
    backfill_limit: int = field(default_factory=lambda: int(os.getenv('CHAT_BACKFILL_LIMIT', '50')))
    # D3-Mini relevance reranking threshold (calibrated on the same [0.0, 1.0] scale).
    jev_thresholds: dict = field(default_factory=lambda: {
        'relevance_min': float(os.getenv('DECISION_RELEVANCE_MIN', os.getenv('JEV_RELEVANCE_MIN', '0.2'))),
    })
    decision_timeout: int = field(default_factory=lambda: int(os.getenv('DECISION_TIMEOUT_SECONDS', os.getenv('JEV_TIMEOUT_SECONDS', '120'))))
    decision_max_retries: int = field(default_factory=lambda: int(os.getenv('DECISION_MAX_RETRIES', os.getenv('JEV_MAX_RETRIES', '2'))))
    # Ingestion routing: D3-Mini judges a bounded sample of each page's cheaply extracted text and
    # escalates unusable pages to the local Gemma4 OCR model on llama.cpp.
    jev_ocr_enabled: bool = field(default_factory=lambda: _env_bool('DECISION_OCR_ENABLED', os.getenv('JEV_OCR_ENABLED', 'false')))
    jev_ocr_min: float = field(default_factory=lambda: float(os.getenv('DECISION_OCR_MIN', os.getenv('JEV_OCR_MIN', '0.5'))))
    jev_ocr_max_pages: int = field(default_factory=lambda: int(os.getenv('DECISION_OCR_MAX_PAGES', os.getenv('JEV_OCR_MAX_PAGES', '200'))))
    jev_ocr_sample_chars: int = field(default_factory=lambda: int(os.getenv('DECISION_OCR_SAMPLE_CHARS', os.getenv('JEV_OCR_SAMPLE_CHARS', '400'))))
    jev_ocr_batch_pages: int = field(default_factory=lambda: int(os.getenv('DECISION_OCR_BATCH_PAGES', os.getenv('JEV_OCR_BATCH_PAGES', '50'))))
    ocr_model: str = field(default_factory=lambda: os.getenv('OCR_MODEL', 'gemma-4-12b-it-qat'))
    ocr_page_timeout: int = field(default_factory=lambda: int(os.getenv('OCR_PAGE_TIMEOUT_SECONDS', '120')))
    # Blank pages are never escalated to vision OCR.
    ocr_blank_page_percent: float = field(default_factory=lambda: float(os.getenv('OCR_BLANK_PAGE_PERCENT', '0.1')))
    # Authentication.
    admin_username: str = field(default_factory=lambda: os.getenv('ADMIN_USERNAME', '').strip())
    admin_password: str = field(default_factory=lambda: password_file(os.getenv('ADMIN_PASSWORD_FILE', ''),
                                                                      os.getenv('ADMIN_PASSWORD', '')), repr=False)
    session_ttl_hours: int = field(default_factory=lambda: int(os.getenv('SESSION_TTL_HOURS', '336')))
    password_iterations: int = field(default_factory=lambda: int(os.getenv('PASSWORD_ITERATIONS', '600000')))
    login_max_attempts: int = field(default_factory=lambda: int(os.getenv('LOGIN_MAX_ATTEMPTS', '5')))
    login_lock_minutes: int = field(default_factory=lambda: int(os.getenv('LOGIN_LOCK_MINUTES', '15')))
    allow_registration: bool = field(default_factory=lambda: _env_bool('REGISTRATION_ENABLED', 'true'))
    session_cookie_secure: bool = field(default_factory=lambda: _env_bool('SESSION_COOKIE_SECURE', 'true'))

    def __post_init__(self):
        import math
        if not 2048 <= self.chat_context <= 65536:
            raise ValueError('CHAT_CONTEXT_TOKENS must be between 2048 and 65536.')
        if not math.isfinite(self.cosine_floor) or not -1 <= self.cosine_floor <= 1:
            raise ValueError('COSINE_SCORE_MIN must be between -1 and 1.')
        if not math.isfinite(self.title_timeout) or self.title_timeout <= 0:
            raise ValueError('CHAT_TITLE_TIMEOUT_SECONDS must be a positive number of seconds.')
        if self.backfill_limit < 0:
            raise ValueError('CHAT_BACKFILL_LIMIT must not be negative.')
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in self.jev_thresholds.values()):
            raise ValueError('Decision thresholds must be finite probabilities between 0 and 1.')
        if self.decision_timeout <= 0:
            raise ValueError('DECISION_TIMEOUT_SECONDS must be positive.')
        if self.decision_max_retries < 0:
            raise ValueError('DECISION_MAX_RETRIES must not be negative.')
        if not math.isfinite(self.jev_ocr_min) or not 0 <= self.jev_ocr_min <= 1:
            raise ValueError('DECISION_OCR_MIN must be a finite probability between 0 and 1.')
        if self.jev_ocr_max_pages < 0:
            raise ValueError('DECISION_OCR_MAX_PAGES must not be negative.')
        if self.jev_ocr_sample_chars < 1:
            raise ValueError('DECISION_OCR_SAMPLE_CHARS must be at least 1.')
        if self.jev_ocr_batch_pages < 1:
            raise ValueError('DECISION_OCR_BATCH_PAGES must be at least 1.')
        if self.ocr_page_timeout <= 0:
            raise ValueError('OCR_PAGE_TIMEOUT_SECONDS must be positive.')
        if not math.isfinite(self.ocr_blank_page_percent) or not 0 <= self.ocr_blank_page_percent <= 100:
            raise ValueError('OCR_BLANK_PAGE_PERCENT must be a percentage between 0 and 100.')
        if not self.ocr_model.strip():
            raise ValueError('OCR_MODEL must not be empty.')
        if bool(self.admin_username) != bool(self.admin_password):
            raise ValueError('ADMIN_USERNAME and ADMIN_PASSWORD must be set together (or both left unset).')
        if self.admin_username and len(self.admin_username) > 32:
            raise ValueError('ADMIN_USERNAME must be at most 32 characters.')
        if self.admin_password:
            problem = password_problem(self.admin_password, self.admin_username)
            if problem:
                raise ValueError(f'ADMIN_PASSWORD does not meet the password policy: {problem}')
        if self.session_ttl_hours < 1:
            raise ValueError('SESSION_TTL_HOURS must be at least 1.')
        if self.password_iterations < 100000:
            raise ValueError('PASSWORD_ITERATIONS must be at least 100000.')
        if self.login_max_attempts < 1:
            raise ValueError('LOGIN_MAX_ATTEMPTS must not be less than 1.')
        if self.login_lock_minutes < 0:
            raise ValueError('LOGIN_LOCK_MINUTES must not be negative.')


class SafeError(Exception):
    """Only deliberately public messages are sent to clients."""


class AuthConfigError(Exception):
    """A misconfigured ADMIN_USERNAME/ADMIN_PASSWORD is a start-up failure, never a 500 and
    never a silently unauthenticated instance."""
