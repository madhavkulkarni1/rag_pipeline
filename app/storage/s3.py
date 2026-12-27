"""S3 upload helper for original source documents.

Credentials are resolved by boto3's standard credential chain. No client or
network connection is created at module import time.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path, PurePosixPath
from typing import Any

import boto3

from app.core.config import settings


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_document_object_key(document_id: str, filename: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", document_id or ""):
        raise ValueError("document_id contains unsupported characters.")
    safe_name = PurePosixPath((filename or "").replace("\\", "/")).name
    if not safe_name or safe_name in {".", ".."}:
        raise ValueError("filename must identify a source file.")
    return f"documents/{document_id}/{safe_name}"


def upload_document(
    file_path: str | Path,
    *,
    document_id: str,
    bucket: str | None = None,
    region: str | None = None,
    expected_sha256: str | None = None,
    client: Any | None = None,
) -> dict[str, str]:
    """Upload one original file privately and return its object reference."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Source document not found: {path}")
    target_bucket = bucket or settings.s3_bucket
    if not target_bucket:
        raise RuntimeError("S3_BUCKET is not configured.")

    digest = _sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"Source hash mismatch before S3 upload: {path.name}")
    key = build_document_object_key(document_id, path.name)
    s3 = client or boto3.client("s3", region_name=region or settings.aws_region)
    s3.upload_file(
        str(path),
        target_bucket,
        key,
        ExtraArgs={
            "ServerSideEncryption": "AES256",
            "Metadata": {"source-sha256": digest},
        },
    )
    return {"bucket": target_bucket, "key": key, "sha256": digest}
