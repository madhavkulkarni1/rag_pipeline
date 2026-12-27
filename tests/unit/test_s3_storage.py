from __future__ import annotations

import hashlib

import pytest

from app.storage.s3 import build_document_object_key, upload_document


def test_object_key_is_namespaced_and_uses_basename():
    assert build_document_object_key("doc_123", "folder/report.pdf") == (
        "documents/doc_123/report.pdf"
    )


@pytest.mark.parametrize("document_id", ["../escape", "bad/id", ""])
def test_object_key_rejects_unsafe_document_id(document_id):
    with pytest.raises(ValueError):
        build_document_object_key(document_id, "file.pdf")


def test_upload_document_sends_checksum_and_private_encryption(tmp_path):
    source = tmp_path / "policy.pdf"
    source.write_bytes(b"sample document")
    captured = {}

    class FakeS3:
        def upload_file(self, filename, bucket, key, ExtraArgs):
            captured.update(filename=filename, bucket=bucket, key=key, extra=ExtraArgs)

    result = upload_document(
        source, document_id="doc_123", bucket="test-bucket", client=FakeS3()
    )
    digest = hashlib.sha256(b"sample document").hexdigest()
    assert result == {
        "bucket": "test-bucket",
        "key": "documents/doc_123/policy.pdf",
        "sha256": digest,
    }
    assert captured["extra"]["ServerSideEncryption"] == "AES256"
    assert captured["extra"]["Metadata"]["source-sha256"] == digest


def test_upload_document_requires_bucket(tmp_path, monkeypatch):
    source = tmp_path / "policy.pdf"
    source.write_bytes(b"sample")
    monkeypatch.setattr("app.storage.s3.settings.s3_bucket", None)
    with pytest.raises(RuntimeError, match="S3_BUCKET"):
        upload_document(source, document_id="doc_123")
