"""Replay two logged runs of one building side by side as a GIF (CPU, needs matplotlib and Pillow).

The replay file holds the orders that were given in each run. They are played through the simulator again, and the
number of people saved has to match the recorded score.
  python -m evacsim.experiments.render_gif docs/media/fire-replay.json docs/media/fire-untrained-vs-trained.gif
"""
import io
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from evacsim.evaluate_floors import _dispatch
from evacsim.generator import generate
from evacsim.world import Simulator

INK, LINE, PERSON, SAFE = "#24292f", "#c9d1d9", "#2f6feb", "#2da44e"
HAZARD = {"fire": ("#f0743e", "orange: fire", "green: exit"), "flood": ("#4fb9c6", "teal: water", "green: terrace"),
          "gas": ("#a475d1", "purple: gas", "green: exits and terrace")}


def positions(layout):
    """Stairs keep one x on every floor, corridors sit in a row, rooms above them."""
    count, xs, place = len(layout.stairs), {}, {}
    for s, stair in enumerate(layout.stairs):
        for node in stair:
            xs[node] = 10 * s / (count - 1)
    for floor, nodes in enumerate(layout.floor_nodes):
        corridors = [n for n in nodes if layout.kinds[n] == "corridor"]
        rooms = [n for n in nodes if layout.kinds[n] == "room"]
        exits = [n for n in nodes if layout.kinds[n] == "exit"]
        for i, n in enumerate(corridors):
            x = 1.6 + 6.8 * i / max(1, len(corridors) - 1)
            beside = any(abs(x - 10 * s / (count - 1)) < .7 for s in range(count))
            place[n] = (x + .9 * beside, floor + .28)
        for i, n in enumerate(rooms):
            place[n] = (1.1 + 7.8 * i / max(1, len(rooms) - 1), floor + .68)
        for i, n in enumerate(exits):
            place[n] = (3.3 + 3.4 * i, floor - .12)
        for n in nodes:
            if n in xs:
                place[n] = (xs[n], floor + .28)
    return place


def frames(case, orders):
    sim = Simulator(case.building, case.timeline)
    while True:
        closed, blocked = sim.round_conditions()
        yield dict(round=sim.round, closed=closed, blocked=blocked, saved=sim.saved, lost=sim.lost,
                   people=[len(q) for q in sim.queues])
        if sim.done:
            return
        _dispatch(sim, "local")
        sim.step({int(f): {int(n): t for n, t in a.items()} for f, a in orders.get(str(sim.round), {}).items()})


def draw(ax, layout, place, frame, title, total, hazard):
    ax.clear()
    ax.set(xlim=(-.9, 10.9), ylim=(-.45, len(layout.floor_nodes) + .05))
    ax.axis("off")
    for floor in range(len(layout.floor_nodes)):
        ax.axhspan(floor - .02, floor + .92, color="#f6f8fa", zorder=0)
    for a, b, _ in layout.edges:
        ax.plot(*zip(place[a], place[b]), color=LINE, lw=1, zorder=1)
    for i, (a, b, _) in enumerate(layout.segments):
        ax.plot(*zip(place[a], place[b]), color="#8c959f", lw=3, zorder=1)
        if i in frame["blocked"]:
            ax.plot((place[a][0] + place[b][0]) / 2, (place[a][1] + place[b][1]) / 2, "x", color=INK, ms=8, mew=2, zorder=4)
    for node, (x, y) in place.items():
        burning = node in frame["closed"]
        safe = any(node == n for n, _ in layout.sinks(hazard))
        ax.plot(x, y, "s", ms=13 if burning else 8, color=HAZARD[hazard][0] if burning else SAFE if safe else "#afb8c1", zorder=2)
        n = frame["people"][node]
        if n:
            ax.scatter([x], [y], s=70 + 22 * n, color=PERSON, zorder=3, edgecolor="white", linewidth=.8)
            ax.text(x, y, str(n), color="white", ha="center", va="center", fontsize=8, weight="bold", zorder=5)
    ax.set_title(f"{title}\nsaved {frame['saved']} of {total}    lost {frame['lost']}", fontsize=12, color=INK)


def main(source, target):
    data = json.load(open(source))
    case = generate(data["seed"], data["hazard"], data["tier"])
    layout, total = case.building.layout, len(case.building.people)
    place, runs, names = positions(layout), [], HAZARD[data["hazard"]]
    for run in data["runs"]:
        played = list(frames(case, run["orders"]))
        if played[-1]["saved"] != run["saved"]:
            raise SystemExit(f"{run['title']}: replay saved {played[-1]['saved']}, the record says {run['saved']}")
        runs.append((run["title"], played))
    fig, axes = plt.subplots(1, len(runs), figsize=(4.7 * len(runs), 1.05 * len(layout.floor_nodes) + 1.1), dpi=90)
    fig.subplots_adjust(left=.01, right=.99, bottom=.07, top=.84, wspace=.03)
    label, images = fig.text(.5, .015, "", ha="center", fontsize=10, color=INK), []
    for t in range(max(len(played) for _, played in runs)):
        for ax, (title, played) in zip(axes, runs):
            draw(ax, layout, place, played[min(t, len(played) - 1)], title, total, data["hazard"])
        label.set_text(f"round {t}     blue: people     {names[1]}     {names[2]}     x: blocked stair")
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png")
        images.append(Image.open(buffer).convert("P", palette=Image.Palette.ADAPTIVE, colors=64))
    images[0].save(target, save_all=True, append_images=images[1:], loop=0, optimize=True,
                   duration=[900] + [380] * (len(images) - 2) + [3500])


if __name__ == "__main__":
    main(*sys.argv[1:])
