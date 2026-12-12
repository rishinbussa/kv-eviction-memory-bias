import argparse
import json
import os
import subprocess
import sys

from kvstudy import report

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def main(run_dir):
    info_path = os.path.join(run_dir, "run_info.json")
    info = json.load(open(info_path)) if os.path.exists(info_path) else {}
    checks_path = os.path.join(run_dir, "checks.json")
    if os.path.exists(checks_path):
        info["checks"] = json.load(open(checks_path))
    pairs_path = os.path.join(run_dir, "pairs.json")
    pairs = [tuple(p) for p in json.load(open(pairs_path))] if os.path.exists(pairs_path) else None
    csv, out = os.path.join(run_dir, "results.csv"), os.path.join(run_dir, "report")
    rates, gaps, stale, causes = report.report(csv, out, extra=info, pairs=pairs)
    print("Stale answers on swapped passages\n", stale.round(3).to_string(index=False), "\n")
    print("Answer survival, original vs swapped (paired)\n", gaps.round(3).to_string(index=False), "\n")
    print("Stale answers by cause\n", causes.round(3).to_string(index=False))
    with open(os.path.join(run_dir, "report", "summary.json")) as f:
        print("SUMMARY " + json.dumps(json.load(f), separators=(",", ":")))


def finished_runs():
    return sorted(os.path.join(RESULTS, d) for d in os.listdir(RESULTS) if os.path.exists(os.path.join(RESULTS, d, "results.csv")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild every table and figure from finished runs.")
    parser.add_argument("run_dirs", nargs="*", help="run folders to rebuild; with none, every run in results/ and then the paper")
    args = parser.parse_args()
    for run in args.run_dirs or finished_runs():
        main(run)
    if not args.run_dirs:
        subprocess.run([sys.executable, os.path.join(HERE, "paper", "make_figures.py"), RESULTS], check=True)
