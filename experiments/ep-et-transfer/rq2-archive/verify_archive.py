#!/usr/bin/env python3
"""Check the frozen RQ2 archive; never load models or execute archived code."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import zipfile

ORIGINAL_ARCHIVE_SHA256 = "3f18d87cd99c72fb71197d490a20aac6ed0c017673ff87ee20e5ac0ab49e8c35"
ARCHIVE_SHA256 = "57a2cc944892c5e4a09aa04a5cd9e5f83ef80498c9e871ae4b30d75b298a3760"
COMMIT = "6b8064fae75898316fc09feddc9a4dde9599c030"
PREFIX = "reproducibility-ru/"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_json(archive, relative):
    return json.loads(archive.read(PREFIX + relative))


def verify_checksums(archive):
    names = archive.namelist()
    require(len(names) == len(set(names)), "Duplicate ZIP member names")
    listed = {}
    for line in archive.read(PREFIX + "SHA256SUMS").decode("utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split(maxsplit=1)
        relative = relative.removeprefix("*")
        path = PurePosixPath(relative)
        require(not path.is_absolute() and ".." not in path.parts,
                "Unsafe path in SHA256SUMS")
        require(relative not in listed, "Duplicate checksum entry")
        actual = sha256(archive.read(PREFIX + relative))
        require(actual == expected, f"Checksum mismatch: {relative}")
        listed[relative] = actual
    require(set(names) == {PREFIX + p for p in listed} | {PREFIX + "SHA256SUMS"},
            "ZIP members do not match SHA256SUMS")
    metadata = read_json(archive, "TRANSLATION.json")
    require(metadata["schema"] == 1, "Unsupported translation metadata")
    require(metadata["ORIGINAL_ARCHIVE_SHA256"] == ORIGINAL_ARCHIVE_SHA256,
            "Unexpected original archive SHA256")
    require(metadata["original_reference_commit"] == COMMIT,
            "Unexpected translation reference commit")
    for original, entry in metadata["files"].items():
        member = entry["translated_member"]
        require(listed[member] == entry["translated_sha256"],
                f"Translated-member checksum mismatch: {original}")
    expected_payload = {p for p in listed if p.startswith(("pilot/", "full/"))}
    require(set(metadata["preserved_payload_sha256"]) == expected_payload,
            "Preserved scientific-payload membership mismatch")
    for member, original_hash in metadata["preserved_payload_sha256"].items():
        require(listed[member] == original_hash,
                f"Historical scientific payload changed: {member}")
    for part in ("pilot", "full"):
        provenance = read_json(archive, part + "/manifest.json")["provenance"]
        require(provenance["commit"] == COMMIT, "Unexpected reference commit")
        for field, file in (("driver_sha256", "run_rq2.py"),
                            ("method_sha256", "rq2-independent-method.md"),
                            ("review_sha256", "rq2-independent-prereview.md")):
            require(provenance[field] == metadata["files"][file]["ORIGINAL_SHA256"],
                    f"Historical provenance mismatch: {field}")
    review = archive.read(PREFIX + "rq2-independent-prereview.md").decode("utf-8")
    lines = set(review.splitlines())
    require("driver_sha256: " + listed["run_rq2.py"] in lines and
            "method_sha256: " + listed["rq2-independent-method.md"] in lines,
            "Translated prereview is not bound to current driver/method")
    state = metadata["current_review"]["status"]
    require(state in ("PENDING", "GO"), "Unexpected translated prereview status")
    require("PREREVIEW: " + state in lines,
            "Translated prereview status differs from translation metadata")
    if state == "PENDING":
        require("PREREVIEW: GO" not in lines,
                "Pending translation must not claim independent GO")
    return len(listed), state


def verify_rows(archive, part, expected_count, expected_passes):
    manifest = read_json(archive, part + "/manifest.json")
    require(manifest["mode"] == part, f"Unexpected manifest mode: {part}")
    rows = [json.loads(line) for line in
            archive.read(PREFIX + part + "/results.jsonl").decode("utf-8").splitlines()
            if line.strip()]
    ids = [row["id"] for row in rows]
    require(ids == manifest["ids"], f"ID/order mismatch: {part}")
    require(len(ids) == len(set(ids)) == expected_count, f"Unexpected ID count: {part}")
    referenced = set()
    counts = {}
    failures = []
    for ordinal, row in enumerate(rows):
        require(row["id"] == row["job"]["id"], f"Job ID mismatch: {part}")
        family = row["job"]["fam"]
        require(family in expected_passes, f"Unknown family: {family}")
        require(row["status"] in ("ok", "failed"), "Unexpected status")
        total, passed = counts.get(family, (0, 0))
        counts[family] = (total + 1, passed + (row["status"] == "ok"))
        if row["status"] == "ok":
            snapshot = row["snapshot"]
            name = snapshot["file"]
            require(PurePosixPath(name).name == name, "Unsafe snapshot filename")
            relative = PREFIX + part + "/" + name
            require(relative not in referenced, "Duplicate checkpoint reference")
            require(sha256(archive.read(relative)) == snapshot["sha256"],
                    f"Checkpoint checksum mismatch: {relative}")
            require(not row["archive_diffs"], "Successful row has archive differences")
            referenced.add(relative)
        else:
            require("snapshot" not in row, "Failed row unexpectedly has a checkpoint")
            require(row.get("error") and row.get("archive_diffs"),
                    "Failed row has no recorded failure evidence")
            failures.append((ordinal, row))
    require(counts == expected_passes, f"Unexpected totals/pass counts: {part}: {counts}")
    actual = {name for name in archive.namelist()
              if name.startswith(PREFIX + part + "/") and name.endswith(".pt")}
    require(actual == referenced, f"Missing or unreferenced checkpoints: {part}")
    if part == "full":
        require({(row["job"]["fam"], row["job"]["seed"], row["job"]["delta"])
                 for _, row in failures} == {("EP", 3, 0.05), ("EP", 4, -0.05)},
                "The two recorded failures have changed")
        for ordinal, _ in failures:
            require(PREFIX + f"full/pair-{ordinal:02d}.pt" not in archive.namelist(),
                    "A checkpoint exists for a failed job")
    return len(rows), len(referenced), counts, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path,
                        default=Path(__file__).with_name("rq2-reproducibility-ru.zip"))
    args = parser.parse_args()
    require(sha256(args.archive.read_bytes()) == ARCHIVE_SHA256,
            "Archive SHA256 does not match the frozen snapshot")
    with zipfile.ZipFile(args.archive) as archive:
        checked, review_status = verify_checksums(archive)
        pilot = verify_rows(archive, "pilot", 2, {"EP": (1, 1), "ET": (1, 1)})
        full = verify_rows(archive, "full", 30, {"EP": (15, 13), "ET": (15, 15)})
    print(f"Archive SHA256: {ARCHIVE_SHA256} OK")
    print(f"SHA256SUMS: {checked} members OK; no unlisted members")
    print(f"Pilot: {pilot[0]} jobs, {pilot[1]} checkpoints")
    print(f"Full: {full[0]} jobs, {full[1]} checkpoints")
    for family in ("ET", "EP"):
        total, passed = full[2][family]
        print(f"{family}: {passed}/{total} recorded archive checks passed")
    for _, row in full[3]:
        print(f"Recorded failure (no checkpoint): {row['id']}")
    print(f"Translated-driver independent prereview: {review_status}; separate from historical GO")
    print("PASS: archive integrity and recorded counts only; no models loaded or retrained")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
