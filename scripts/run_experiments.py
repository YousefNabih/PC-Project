#!/usr/bin/env python3
"""Run automation and statistical summary for Drone Swarm Scheduler (F7)."""

import argparse
import csv
import math
import os
import subprocess
import sys
from collections import defaultdict


def compute_stats(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / (n - 1) if n > 1 else 0.0
    ci95 = 1.96 * math.sqrt(var / n)

    def pct(p):
        idx = p * (n - 1)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        frac = idx - lo
        return vals[lo] * (1.0 - frac) + vals[hi] * frac

    return mean, ci95, pct(0.95), pct(0.99)


def run_benchmark(binary_path, reps, gens, pop, out_csv):
    env = os.environ.copy()
    env.setdefault("OMP_PROC_BIND", "close")
    env.setdefault("OMP_PLACES", "cores")

    cmd = [binary_path, "--reps", str(reps), "--gens", str(gens), "--pop", str(pop)]
    print(f"Running: {' '.join(cmd)}")
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)

    with open(out_csv, "w", newline="") as f:
        f.write(res.stdout)
    print(f"Saved raw CSV results to {out_csv}\n")

    rows = list(csv.DictReader(res.stdout.splitlines()))
    print(f"{'N':>4} {'M':>3} {'Algo':>12} {'P':>2} | {'Mean (ms)':>10} {'±95% CI':>9} {'p95':>8} {'Speedup':>8} {'Makespan':>10}")
    print("-" * 80)
    for r in rows:
        print(
            f"{int(r['N']):>4} {int(r['M']):>3} {r['algo']:>12} {int(r['threads']):>2} | "
            f"{float(r['mean_ms']):>10.3f} {float(r['ci95_ms']):>9.3f} {float(r['p95_ms']):>8.3f} "
            f"{float(r['speedup']):>7.2f}x {float(r['mean_makespan_ms']):>10.2f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Automate OpenMP scheduler benchmarks")
    parser.add_argument("--bench-bin", default="./build/scheduler_bench", help="Path to scheduler_bench executable")
    parser.add_argument("--reps", type=int, default=10, help="Repetitions per configuration (R_min)")
    parser.add_argument("--gens", type=int, default=30, help="Fixed generations for P3 speedup")
    parser.add_argument("--pop", type=int, default=64, help="GA population size")
    parser.add_argument("--out", default="results.csv", help="Output CSV path")
    args = parser.parse_args()

    if not os.path.exists(args.bench_bin):
        print(f"Error: benchmark binary not found at {args.bench_bin}", file=sys.stderr)
        sys.exit(1)

    run_benchmark(args.bench_bin, args.reps, args.gens, args.pop, args.out)


if __name__ == "__main__":
    main()
