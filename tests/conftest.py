"""Pytest fixtures for isolated DB, storage, real PDF/DOCX creation, and mocked Gemini APIs."""

from collections.abc import Generator
import hashlib
import os
from pathlib import Path
import tempfile

import docx
import pymupdf
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

# Configure test environment BEFORE importing app modules
_TEST_ROOT = Path(tempfile.mkdtemp(prefix="documind_test_"))
os.environ["APP_ENV"] = "test"
os.environ["DATABASE_URL"] = f"sqlite:///{(_TEST_ROOT / 'test.db').as_posix()}"
os.environ["UPLOAD_DIRECTORY"] = str(_TEST_ROOT / "uploads")
os.environ["FAISS_INDEX_DIRECTORY"] = str(_TEST_ROOT / "faiss")
os.environ["JWT_SECRET_KEY"] = "test_secret_key_for_pytest_at_least_32_chars"
os.environ["GEMINI_API_KEY"] = "test-fake-key-for-mocked-tests"

from backend.core.config import get_settings  # noqa: E402

get_settings.cache_clear()

from backend.database.connection import Base, get_db  # noqa: E402
from backend.main import app  # noqa: E402


test_engine = create_engine(
    os.environ["DATABASE_URL"],
    connect_args={"check_same_thread": False},
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


def override_get_db() -> Generator[Session, None, None]:
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db


@pytest.fixture(autouse=True)
def reset_database():
    """Recreate all tables before each test for strict isolation."""
    Base.metadata.drop_all(bind=test_engine)
    Base.metadata.create_all(bind=test_engine)
    get_settings().ensure_directories()
    yield


@pytest.fixture()
def client() -> Generator[TestClient, None, None]:
    with TestClient(app) as c:
        yield c


def deterministic_embed_texts(texts: list[str] | tuple[str, ...]) -> np.ndarray:
    """Create deterministic 32-dim L2-normalized vectors based on word/character n-grams."""
    dim = 32
    vectors = []
    for text in texts:
        vec = np.zeros(dim, dtype=np.float32)
        words = [w.strip(".,!?;:\"'()[]{}").lower() for w in text.split()]
        for w in words:
            if len(w) < 2:
                continue
            digest = hashlib.md5(w.encode("utf-8")).digest()
            idx = digest[0] % dim
            sign = 1.0 if digest[1] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        else:
            vec[0] = 1.0
        vectors.append(vec)
    return np.array(vectors, dtype=np.float32)


def deterministic_embed_query(query: str) -> np.ndarray:
    return deterministic_embed_texts([query])[0]


def make_pdf_bytes(pages: list[str]) -> bytes:
    """Generate a real multi-page PDF in memory using PyMuPDF."""
    doc = pymupdf.open()
    for page_text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), page_text)
    data = doc.tobytes()
    doc.close()
    return data


def make_docx_bytes(paragraphs: list[str]) -> bytes:
    """Generate a real DOCX file in memory using python-docx."""
    from io import BytesIO

    document = docx.Document()
    for p in paragraphs:
        document.add_paragraph(p)
    buf = BytesIO()
    document.save(buf)
    return buf.getvalue()


def register_and_login(
    client: TestClient, username: str, email: str, password: str = "StrongPass123!"
) -> dict[str, str]:
    """Register a user and return Authorization headers."""
    resp = client.post(
        "/api/auth/register",
        json={"username": username, "email": email, "password": password},
    )
    assert resp.status_code == 201, resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def set_user_role(username: str, role: str) -> None:
    """Test helper to set a user's role directly in the test database."""
    from backend.database.models import User

    db = TestingSessionLocal()
    try:
        user = db.query(User).filter(User.username == username).first()
        assert user is not None
        user.role = role
        db.commit()
    finally:
        db.close()
