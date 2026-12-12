"""Create separate NFC UTF-8 and Excel UTF-8-SIG copies with provenance.

No source overwrite, inferred encoding conversion, synonym merge, or label
removal. Mojibake recovery requires an explicit independently verified value.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import unicodedata as ud
from collections import Counter, defaultdict
from pathlib import Path

from scripts.audit_encoding import ROOT, issues_in, strict_csv


def normalize_value(value: str, *, verified_replacement: str | None = None) -> str:
    risks = {"replacement_character", "unusual_control", "possible_mojibake_needs_evidence", "embedded_bom"}
    if risks.intersection(issues_in(value)) and verified_replacement is None:
        raise ValueError("uncertain text requires independent source evidence")
    return ud.normalize("NFC", verified_replacement if verified_replacement is not None else value)


def corrected_copy(source: Path, target: Path, *, excel: bool = False) -> dict:
    if source.resolve() == target.resolve() or target.exists():
        raise FileExistsError("corrected output must be separate and new")
    header, rows, info = strict_csv(source)
    corrected = []
    changed_rows = 0
    for row in rows:
        new = [normalize_value(value) for value in row]
        # Only surrounding whitespace in the transcript is removed. Pipe
        # positions and gloss spelling/multiword boundaries remain intact.
        if "Sentence" in header:
            i = header.index("Sentence")
            new[i] = new[i].strip()
        changed_rows += int(new != row)
        corrected.append(new)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8-sig" if excel else "utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(corrected)
    actual_header, actual_rows, actual_info = strict_csv(target)
    if actual_header != header or actual_rows != corrected:
        raise ValueError("CSV serialization round-trip failed")
    return {"source": str(source), "source_sha256": info["sha256"], "output": str(target),
            "output_sha256": actual_info["sha256"], "encoding": actual_info["encoding"],
            "rows": len(rows), "changed_rows": changed_rows,
            "normalization": "NFC; strip transcript edges only; gloss pipes unchanged"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=ROOT / "data/corrected/encoding_v1")
    parser.add_argument("--excel-root", type=Path, default=ROOT / "outputs/encoding_excel")
    args = parser.parse_args()
    audit = json.loads((ROOT / "reports/encoding_audit.json").read_text(encoding="utf-8"))
    records = []
    mapping = Counter()
    # Idempotent reuse is allowed only when input and output hashes still match.
    ledger = args.output_root / "CORRECTED_MANIFEST.json"
    if ledger.exists():
        previous = json.loads(ledger.read_text(encoding="utf-8"))
        for item in previous["files"]:
            for key, expected in (("source", "source_sha256"), ("output", "output_sha256")):
                if hashlib.sha256(Path(item[key]).read_bytes()).hexdigest() != item[expected]:
                    raise ValueError("existing corrected-copy identity changed")
        print(json.dumps({"status": "reused_verified", "files": len(previous["files"])}))
        return
    for record in audit["files"]:
        source = Path(record["file"])
        header, rows, _ = strict_csv(source)
        if "Sign_sentence" in header:
            col = header.index("Sign_sentence")
            for row in rows:
                for raw in row[col].split("|"):
                    mapping[(raw, ud.normalize("NFC", raw.strip()))] += 1
        relative = source.relative_to(ROOT)
        records.append(corrected_copy(source, args.output_root / relative))
        records.append(corrected_copy(source, args.excel_root / relative, excel=True))
    by_after = defaultdict(set)
    before_normalized = defaultdict(set)
    for (before, after), count in mapping.items():
        if after:
            by_after[after].add(before)
            before_normalized[after].add(ud.normalize("NFC", before.strip()))
    with (ROOT / "reports/gloss_normalization_mapping.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["before", "after", "occurrences_in_audited_csvs", "action", "existing_raw_forms"])
        for (before, after), count in sorted(mapping.items()):
            writer.writerow([before, after, count, "QUARANTINE_EMPTY_SEGMENT" if not after else
                             "NFC_AND_EXISTING_TOKEN_STRIP" if before != after else "UNCHANGED",
                             len(by_after[after]) if after else 0])
    result = {"files": records, "source_overwritten": False, "active_labels_changed": False,
              "mojibake_recoveries": 0, "raw_gloss_forms": len(mapping),
              "normalized_nonempty_glosses": len(by_after),
              "normalizations_already_applied_by_tokenizer": sum(a != b for a, b in mapping),
              "normalized_labels_with_multiple_raw_forms": sum(len(v) > 1 for v in by_after.values()),
              "new_encoder_collisions": sum(len(v) > 1 for v in before_normalized.values()),
              "active_tensor_or_split_invalidation_required": False,
              "warning": "Mapping occurrence counts include source/derived duplication; not train frequency."}
    ledger.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "files"}, ensure_ascii=True))


if __name__ == "__main__":
    main()
