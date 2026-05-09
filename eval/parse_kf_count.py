"""Derive {id: kf_count} from a phase6 results JSON.

kf_count = sum of len(track['keyframes']) over all tracks in entry['output'].
Errors yield kf_count=None (parse fail / non-list output).
Usage: python eval/parse_kf_count.py eval/results_phase6_run10_r1exp.json
"""
import json
import sys


def kf_count(output):
    if not isinstance(output, list):
        return None
    n = 0
    for track in output:
        kfs = track.get("keyframes") if isinstance(track, dict) else None
        if isinstance(kfs, list):
            n += len(kfs)
    return n


def main(path: str) -> None:
    with open(path) as f:
        data = json.load(f)
    out = {entry["id"]: kf_count(entry.get("output")) for entry in data["results"]}
    json.dump(out, sys.stdout, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
