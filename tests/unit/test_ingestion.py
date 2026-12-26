import json
from pathlib import Path

from ingest_documents import ingest


def test_manifest_records_configured_raw_root_and_outputs_are_deterministic(tmp_path: Path):
    raw_root = tmp_path / "custom_raw"
    output_dir = tmp_path / "processed"
    raw_root.mkdir()
    (raw_root / "nested").mkdir()
    (raw_root / "nested" / "sample.md").write_text(
        "First paragraph.\\n\\nSecond paragraph.", encoding="utf-8"
    )

    first = ingest(raw_root, output_dir)
    first_files = {
        name: (output_dir / name).read_bytes()
        for name in ("pages.jsonl", "chunks.jsonl", "manifest.json")
    }
    second = ingest(raw_root, output_dir)
    second_files = {
        name: (output_dir / name).read_bytes()
        for name in ("pages.jsonl", "chunks.jsonl", "manifest.json")
    }

    assert first["raw_root"] == raw_root.as_posix()
    assert second["raw_root"] == raw_root.as_posix()
    assert first_files == second_files
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["documents"][0]["relative_path"] == "nested/sample.md"
