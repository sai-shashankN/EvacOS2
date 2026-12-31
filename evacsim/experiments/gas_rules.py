"""Compare gas rules on the CPU. Usage: gas_rules FIRST COUNT WORKERS OUT.json ARM [ARM ...]"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np

from evacsim.gas import play
from evacsim.generator import generate


def run(task):
    seed, tier, arm = task
    case = generate(seed, "gas", tier)
    start = perf_counter()
    result = play(case, arm)
    return [100 * result["saved"] / result["total"], 100 * case.ceiling_saved / result["total"], perf_counter() - start]


def main(first, count, workers, out, *arms):
    first, count = int(first), int(count)
    tasks = [(s, t, a) for a in arms for s in range(first, first + count) for t in ("medium", "hard")]
    with ProcessPoolExecutor(int(workers)) as pool:
        rows = np.array(list(pool.map(run, tasks))).reshape(len(arms), count, 2, 3)
    saved = {a: rows[i, :, :, 0] for i, a in enumerate(arms)}  # building x tier
    json.dump({"seeds": [first, first + count - 1], "saved_percent": {a: v.tolist() for a, v in saved.items()}},
              open(out, "w"))
    print("ceiling medium %.1f hard %.1f" % tuple(rows[0, :, :, 1].mean(0)))
    for i, a in enumerate(arms):
        print(f"{a:18s} medium {saved[a][:, 0].mean():5.1f} hard {saved[a][:, 1].mean():5.1f} "
              f"avg {saved[a].mean():5.1f}   {rows[i, :, :, 2].mean():.1f}s")


if __name__ == "__main__":
    main(*sys.argv[1:])
