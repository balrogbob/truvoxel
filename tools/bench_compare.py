#!/usr/bin/env python3
"""Compare two TruVoxel benchmark results (truvoxel --benchmark ... --bench-out X.json; M14a).

    tools/bench_compare.py BASE.json NEW.json [--fail-above PERCENT] [--metrics frame,gpu,passes,steps,memory]
                                              [--scenario NAME ...] [--min-ms MS]
    tools/bench_compare.py --self-test RESULT.json

Per scenario present in both files it prints the delta of the summary values (NEW against BASE, in percent):
frame time (mean, median, p95, p99), GPU time and each GPU pass (median), CPU time, average steps per ray, unique
voxels, scene memory, and the edit latency. For times, steps and memory lower is better: an increase above
--fail-above is a regression (flagged "REGRESSION"). Unique voxels and fps are informational (a drop above the
threshold is flagged as well). With --fail-above P the exit status is 1 when any regression exceeds P percent,
0 otherwise; without it the tool only reports (exit 0). Exit status 2: unreadable input or no common scenario.

Pass times below --min-ms (default 0.05) in both files are listed but never flagged (timer noise).
Results of different devices, render sizes or build types are compared anyway, with a warning.
--self-test RESULT.json (CTest): RESULT against itself must pass --fail-above 1 and against a copy whose frame, GPU and
pass times are 1.5x must fail --fail-above 20 (exit 0 when both hold, else 1).
"""
import argparse
import json
import sys


def load(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as err:
        print("error: cannot read %s: %s" % (path, err), file=sys.stderr)
        sys.exit(2)
    if data.get("schema") != "truvoxel-bench-1":
        print("error: %s is not a truvoxel-bench-1 result" % path, file=sys.stderr)
        sys.exit(2)
    return data


def get(d, *path, default=None):
    for key in path:
        if not isinstance(d, dict) or key not in d:
            return default
        d = d[key]
    return d


def delta(old, new):
    if old is None or new is None:
        return None
    if old == 0:
        return 0.0 if new == 0 else float("inf")
    return (new - old) / abs(old) * 100.0


def collect(scenario, groups):
    """(label, group, value, lower_is_better, is_time) rows for one scenario's summary."""
    s = scenario.get("summary", {})
    rows = []
    if "frame" in groups:
        for stat in ("mean", "median", "p95", "p99"):
            rows.append(("frame_ms.%s" % stat, "frame", get(s, "frame_ms", stat), True, True))
        rows.append(("fps_median", "frame", get(s, "fps_median"), False, False))
    if "gpu" in groups:
        rows.append(("gpu_ms.median", "gpu", get(s, "gpu_ms", "median"), True, True))
        rows.append(("gpu_ms.p95", "gpu", get(s, "gpu_ms", "p95"), True, True))
        rows.append(("cpu_ms.median", "gpu", get(s, "cpu_ms", "median"), True, True))
    if "passes" in groups:
        for name, st in sorted(s.get("passes", {}).items()):
            rows.append(("pass.%s" % name, "passes", st.get("median"), True, True))
    if "steps" in groups:
        rows.append(("avg_steps.median", "steps", get(s, "avg_steps", "median"), True, False))
        rows.append(("unique_voxels.median", "steps", get(s, "unique_voxels", "median"), False, False))
    if "memory" in groups:
        rows.append(("scene_mib", "memory", s.get("scene_mib"), True, False))
        rows.append(("alloc_used_mib", "memory", s.get("alloc_used_mib"), True, False))
    edit = scenario.get("edit")
    if edit is not None and "frame" in groups:
        rows.append(("edit.latency_frames_max", "frame", edit.get("latency_frames_max"), True, False))
        rows.append(("edit.latency_ms_median", "frame", edit.get("latency_ms_median"), True, True))
    return rows


def fmt(v):
    if v is None:
        return "-"
    if abs(v) >= 1e6:
        return "%.3fM" % (v / 1e6)
    if abs(v) >= 1000:
        return "%.1f" % v
    return "%.4g" % v


def slowed(data, factor=1.5):
    """A copy of a result whose times are `factor` times larger (for --self-test)."""
    import copy
    out = copy.deepcopy(data)
    for sc in out.get("scenarios", []):
        s = sc.get("summary", {})
        for key in ("frame_ms", "gpu_ms", "cpu_ms"):
            for stat in list(s.get(key, {})):
                s[key][stat] *= factor
        for st in s.get("passes", {}).values():
            for stat in list(st):
                st[stat] *= factor
    return out


def main():
    ap = argparse.ArgumentParser(description="Compare two TruVoxel benchmark JSON results.")
    ap.add_argument("base")
    ap.add_argument("new", nargs="?")
    ap.add_argument("--self-test", action="store_true", help="BASE against itself and against a slowed copy")
    ap.add_argument("--fail-above", type=float, default=None, metavar="PERCENT",
                    help="exit 1 if any metric regresses by more than PERCENT")
    ap.add_argument("--metrics", default="frame,gpu,passes,steps,memory",
                    help="comma separated groups: frame, gpu, passes, steps, memory (default: all)")
    ap.add_argument("--scenario", action="append", default=[], help="only this scenario (repeatable)")
    ap.add_argument("--min-ms", type=float, default=0.05, help="time values below this in both files are never flagged")
    args = ap.parse_args()

    groups = set(g.strip() for g in args.metrics.split(",") if g.strip())
    if args.self_test:
        base = load(args.base)
        ok_same = compare(base, base, args, groups, args.base, args.base, 1.0) == 0
        ok_slow = compare(base, slowed(base), args, groups, args.base, "<1.5x slower>", 20.0) == 1
        print("self-test: identical %s, slowed %s" % ("ok" if ok_same else "FAILED", "ok" if ok_slow else "FAILED"))
        return 0 if ok_same and ok_slow else 1
    if args.new is None:
        ap.error("NEW.json is required")
    return compare(load(args.base), load(args.new), args, groups, args.base, args.new, args.fail_above)


def compare(base, new, args, groups, base_name, new_name, fail_above):

    for label, path in (("device", ("device", "name")), ("build type", ("build", "type")), ("small", ("build", "small"))):
        a, b = get(base, *path), get(new, *path)
        if a != b:
            print("warning: %s differs: %s vs %s" % (label, a, b))
    print("base: %s (git %s)   new: %s (git %s)" % (base_name, get(base, "build", "git"), new_name, get(new, "build", "git")))

    base_sc = {s["name"]: s for s in base.get("scenarios", [])}
    new_sc = {s["name"]: s for s in new.get("scenarios", [])}
    common = [n for n in new_sc if n in base_sc and (not args.scenario or n in args.scenario)]
    for n in new_sc:
        if n not in base_sc:
            print("note: scenario %s is only in %s" % (n, new_name))
    for n in base_sc:
        if n not in new_sc:
            print("note: scenario %s is only in %s" % (n, base_name))
    if not common:
        print("error: no scenario in common", file=sys.stderr)
        return 2

    regressions = []
    for name in common:
        a, b = base_sc[name], new_sc[name]
        ra, rb = a.get("render", {}), b.get("render", {})
        if (ra.get("width"), ra.get("height")) != (rb.get("width"), rb.get("height")):
            print("warning: %s: render size differs: %sx%s vs %sx%s" %
                  (name, ra.get("width"), ra.get("height"), rb.get("width"), rb.get("height")))
        if a.get("backend") != b.get("backend"):
            print("warning: %s: backend differs: %s vs %s" % (name, a.get("backend"), b.get("backend")))
        print("\n== %s  (%s, %s frames -> %s frames)" % (name, rb.get("width", "?"), a.get("frames"), b.get("frames")))
        print("  %-26s %12s %12s %9s" % ("metric", "base", "new", "delta"))
        old_rows = {r[0]: r for r in collect(a, groups)}
        for label, group, new_value, lower_better, is_time in collect(b, groups):
            old = old_rows.get(label)
            if old is None:
                print("  %-26s %12s %12s %9s" % (label, "-", fmt(new_value), "new"))
                continue
            old_value = old[2]
            d = delta(old_value, new_value)
            flag = ""
            if d is not None:
                worse = d if lower_better else -d
                small = is_time and old_value is not None and new_value is not None and \
                    max(abs(old_value), abs(new_value)) < args.min_ms
                if fail_above is not None and worse > fail_above and not small:
                    flag = "  REGRESSION"
                    regressions.append((name, label, d))
                elif worse > 0 and fail_above is not None and worse > fail_above:
                    flag = "  (below --min-ms)"
            ds = "-" if d is None else ("%+.1f%%" % d if d != float("inf") else "+inf")
            print("  %-26s %12s %12s %9s%s" % (label, fmt(old_value), fmt(new_value), ds, flag))
        for t in b.get("targets", []):
            print("  target %-20s %s (%s %s %s)" % (t.get("name"), t.get("status"), fmt(t.get("value")),
                                                   t.get("op"), fmt(t.get("limit"))))

    print()
    if regressions:
        print("%d regression(s) above %.1f%%:" % (len(regressions), fail_above))
        for name, label, d in regressions:
            print("  %s %s %+.1f%%" % (name, label, d))
        return 1
    print("no regression above the threshold" if fail_above is not None else "done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
