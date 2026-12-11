import argparse
import json
import os

from kvstudy import report


def main(run_dir):
    info_path = os.path.join(run_dir, "run_info.json")
    info = json.load(open(info_path)) if os.path.exists(info_path) else {}
    checks_path = os.path.join(run_dir, "checks.json")
    if os.path.exists(checks_path):
        info["checks"] = json.load(open(checks_path))
    pairs_path = os.path.join(run_dir, "pairs.json")
    pairs = [tuple(p) for p in json.load(open(pairs_path))] if os.path.exists(pairs_path) else None
    rates, gaps, stale, causes = report.report(os.path.join(run_dir, "results.csv"), os.path.join(run_dir, "report"), extra=info, pairs=pairs)
    print("Stale answers on swapped passages\n", stale.round(3).to_string(index=False), "\n")
    print("Answer survival, original vs swapped (paired)\n", gaps.round(3).to_string(index=False), "\n")
    print("Stale answers by cause\n", causes.round(3).to_string(index=False))
    with open(os.path.join(run_dir, "report", "summary.json")) as f:
        print("SUMMARY " + json.dumps(json.load(f), separators=(",", ":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild every table and figure from a finished run.")
    parser.add_argument("run_dir")
    main(parser.parse_args().run_dir)
