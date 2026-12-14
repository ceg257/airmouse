"""Evaluate a single real-device trial session (UTF-8 CSV, one configuration).

    python tools/evaluate_trial.py --template trial.csv
    python tools/evaluate_trial.py trial.csv

--template alone prints the header. A file destination must be new.
One action per row, e.g. single,double,0,310,, or double,double,1,253,,
expected and actual use the same action labels (single, double, right_click,
freeze, scroll, drag, or consistent custom labels). Record the final system
output, not a model proposal. Use none for a confirmed miss, other or
multiple for unexpected output. desktop_success is observed task completion
(1/0), independent of output matching. latency_ms is measured from gesture
onset to system output. Background intervals must not overlap action rows or
each other; e.g. background,,,,120,0 for two minutes without false triggers.

Blank or unknown means unobserved. Recall and directional confusion use
known outputs including misses. Desktop rates use known outcomes. Latency
uses measured matching outputs only, linearly interpolated at (n-1)*p.
Background rate pools only intervals with both seconds and event counts.
Rates are fractions except per_hour. Undefined metrics are JSON null.
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict


FIELDS = ("expected", "actual", "desktop_success", "latency_ms",
          "duration_s", "false_triggers")


def number(value):
    if not value:
        return None
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("expected a finite nonnegative number")
    return result


def parse(row):
    if None in row or None in row.values():
        raise ValueError("wrong number of fields")
    expected, actual, success, latency, seconds, events = (
        "" if row[key].strip().lower() == "unknown" else row[key].strip()
        for key in FIELDS
    )
    if expected == "background":
        if actual or success or latency:
            raise ValueError("background only uses duration_s and false_triggers")
        duration = number(seconds)
        if duration == 0 or (events and not events.isdecimal()):
            raise ValueError("use positive seconds and a nonnegative integer count")
        return expected, (duration, int(events) if events else None)
    if not expected or expected == "none" or seconds or events:
        raise ValueError("action requires expected and empty background fields")
    if success not in ("", "1", "0"):
        raise ValueError("desktop_success must be 1, 0 or unknown")
    if actual == "none" and latency:
        raise ValueError("a missed output cannot have latency")
    return expected, (actual, int(success) if success else None, number(latency))


def ratio(n, d):
    return n / d if d else None


def summarize(rows):
    outcomes = [s for _, s, _ in rows if s is not None]
    delays = sorted(t for match, _, t in rows if match and t is not None)

    def percentile(p):
        if not delays:
            return None
        index = p * (len(delays) - 1)
        low = int(index)
        return delays[low] + (delays[math.ceil(index)] - delays[low]) * (index - low)

    return {
        "trials": len(rows),
        "desktop": {"successes": sum(outcomes), "known": len(outcomes),
                    "success_rate": ratio(sum(outcomes), len(outcomes))},
        "latency_ms": {"n": len(delays), "p50": percentile(.5), "p90": percentile(.9)},
    }


def evaluate(stream):
    reader = csv.DictReader(stream, strict=True)
    if sorted(reader.fieldnames or []) != sorted(FIELDS):
        raise ValueError("expected columns: " + ",".join(FIELDS))
    actions = defaultdict(list)
    background = []
    for row in reader:
        try:
            label, data = parse(row)
        except ValueError as exc:
            raise ValueError(f"line {reader.line_num}: {exc}") from exc
        if label == "background":
            background.append(data)
        else:
            actions[label].append(data)

    overall = []
    classes = {}
    confusion = {}
    for label, trials in actions.items():
        known = [a for a, _, _ in trials if a]
        hits = known.count(label)
        scored = [(a == label, s, t) for a, s, t in trials]
        overall.extend(scored)
        classes[label] = {
            **summarize(scored), "known_outputs": len(known), "hits": hits,
            "misses": known.count("none"), "recall": ratio(hits, len(known)),
        }
    for source, target in (("single", "double"), ("double", "single")):
        outputs = [a for a, _, _ in actions.get(source, []) if a]
        count = outputs.count(target)
        confusion[f"{source}_as_{target}"] = {
            "count": count if outputs else None, "known_outputs": len(outputs),
            "rate": ratio(count, len(outputs)),
        }

    complete = [(d, e) for d, e in background if d is not None and e is not None]
    seconds = sum(d for d, _ in complete)
    events = sum(e for _, e in complete)
    return {
        "overall": summarize(overall), "by_class": classes, "confusion": confusion,
        "background": {
            "intervals": len(background), "used": len(complete),
            "duration_s": seconds or None, "false_triggers": events if complete else None,
            "per_hour": ratio(events * 3600, seconds),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("csv_file", nargs="?")
    choice.add_argument("--template", nargs="?", const="-", metavar="FILE")
    args = parser.parse_args()
    try:
        if args.template == "-":
            print(",".join(FIELDS))
        elif args.template:
            with open(args.template, "x", encoding="utf-8", newline="") as stream:
                csv.writer(stream).writerow(FIELDS)
        else:
            with open(args.csv_file, encoding="utf-8-sig", newline="") as stream:
                print(json.dumps(evaluate(stream), indent=2, allow_nan=False))
    except (OSError, ValueError, csv.Error, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
