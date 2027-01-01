"""Hard fire: which buildings does the lookahead helper rescue, does queue balancing already do it, and what do its orders change?"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import evacsim.experiments.oncall_room as room
from evacsim.evaluate_floors import _scripted
from evacsim.generator import generate


def run(seed):
    case = generate(seed, "fire", "hard")
    b = _scripted((case, "balance"))["saved_percent"]
    n, f, o = (room.play(case, a)[0] for a in ("nearest", "fair", "foresight"))
    L = case.building.layout
    return seed, n, b, f, o, 100 * case.ceiling_saved / len(case.building.people), len(L.floor_nodes), len(L.stairs), len(case.building.people)


if __name__ == "__main__":
    first, count = int(sys.argv[1]), int(sys.argv[2])
    with ProcessPoolExecutor(int(sys.argv[3])) as pool:
        x = np.array(list(pool.map(run, range(first, first + count))))
    g = np.random.default_rng(6)
    i = g.integers(len(x), size=(10000, len(x)))
    print("means nearest balance fair foresight ceiling", x[:, 1:6].mean(0).round(1))
    for name, a, b in (("fair-nearest", 3, 1), ("fair-balance", 3, 2), ("balance-nearest", 2, 1), ("foresight-nearest", 4, 1)):
        d = x[:, a] - x[:, b]
        q = np.quantile(d[i].mean(1), [.025, .975])
        s = np.sort(d)[::-1]
        print(f"{name} {d.mean():+.2f} [{q[0]:+.2f},{q[1]:+.2f}] up>3: {(d > 3).sum()} down>3: {(d < -3).sum()} top5 {s[:5].round(0)} bottom3 {s[-3:].round(0)}")
    low = x[:, 1] < np.quantile(x[:, 1], .2)
    print("worst fifth by nearest:", x[low, 1:6].mean(0).round(1), "n", low.sum())
    print("seed nearest balance fair foresight ceiling floors stairs people, largest fair gains")
    for r in x[np.argsort(x[:, 1] - x[:, 3])][:12]:
        print(*r.round(0).astype(int))
