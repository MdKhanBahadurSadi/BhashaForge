"""License ledger: every data/model source recorded with its licence.

The ledger is a JSON file so it can be diffed and reviewed in git.
Validation checks that each entry names a source and a recognised
licence; unknown licences are flagged, never silently accepted.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

KNOWN_LICENSES = {
    "Apache-2.0",
    "MIT",
    "BSD-3-Clause",
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "CC-BY-NC-4.0",
    "Qwen-Research",  # non-commercial; flagged so it is never used by accident
}


@dataclass
class LedgerEntry:
    source: str
    license: str
    url: str = ""
    allowed_use: str = ""
    notes: str = ""
    sample: bool = False  # True for demo/sample entries, never real provenance


@dataclass
class LicenseLedger:
    entries: list[LedgerEntry] = field(default_factory=list)

    def add(self, entry: LedgerEntry) -> None:
        self.entries.append(entry)

    def validate(self) -> list[str]:
        """Return problems: missing fields, unknown licences, duplicates."""
        problems: list[str] = []
        seen: set[str] = set()
        for entry in self.entries:
            if not entry.source.strip():
                problems.append("entry with empty source")
            if not entry.license.strip():
                problems.append(f"{entry.source!r}: missing license")
            elif entry.license not in KNOWN_LICENSES:
                problems.append(f"{entry.source!r}: unknown license {entry.license!r}")
            if entry.source in seen:
                problems.append(f"duplicate source {entry.source!r}")
            seen.add(entry.source)
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {"entries": [asdict(e) for e in self.entries]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LicenseLedger":
        return cls(entries=[LedgerEntry(**e) for e in data.get("entries", [])])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "LicenseLedger":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


def sample_ledger() -> LicenseLedger:
    """Demo ledger for sample mode — every entry labelled sample=True."""
    ledger = LicenseLedger()
    ledger.add(LedgerEntry(
        source="sample_corpus (demo data shipped in data/sample/)",
        license="CC0-1.0",
        allowed_use="demo only",
        notes="Hand-written sample documents; not a real training source.",
        sample=True,
    ))
    ledger.add(LedgerEntry(
        source="Qwen/Qwen2.5-1.5B-Instruct (base model)",
        license="Apache-2.0",
        url="https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct",
        allowed_use="commercial use allowed under Apache-2.0",
        notes="Qwen2.5-3B-Instruct is Qwen Research (non-commercial) — not used.",
        sample=True,
    ))
    ledger.add(LedgerEntry(
        source="BornoBoonon Bangla Wikipedia corpus (planned CPT source)",
        license="CC-BY-SA-4.0",
        allowed_use="share-alike; attribution required",
        notes="Sample entry: confirm exact dump licence before real training.",
        sample=True,
    ))
    return ledger
