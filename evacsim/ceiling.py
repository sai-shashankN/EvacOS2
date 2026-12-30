"""Time-expanded maximum-flow upper bound on the number saved."""
import networkx as nx

from .world import Building, HazardTimeline


def ceiling(building: Building, timeline: HazardTimeline) -> int:
    layout = building.layout
    horizon = layout.horizon
    size = len(layout.floors)
    source, sink = -1, -2
    graph = nx.DiGraph()
    graph.add_nodes_from((source, sink))
    total = len(building.people)
    if not total:
        return 0
    initial = {}
    for node, _ in building.people:
        initial[node] = initial.get(node, 0) + 1
    graph.add_edges_from((source, node, {"capacity": count}) for node, count in initial.items())
    deadlines = timeline.deadlines
    # t-indexed vertices hold the people present before movement in round t.
    # D permits departure but prevents arrival or waiting in that round.
    for t in range(horizon):
        base = t * size
        after = base + size
        for node, deadline in enumerate(deadlines):
            if t < deadline and t + 1 < horizon:
                graph.add_edge(base + node, after + node, capacity=total)
        if t + 1 < horizon:
            for a, b, capacity in layout.edges + layout.segments:
                if t <= deadlines[a] and t < deadlines[b]:
                    graph.add_edge(base + a, after + b, capacity=capacity)
                if t <= deadlines[b] and t < deadlines[a]:
                    graph.add_edge(base + b, after + a, capacity=capacity)
        for node, capacity in layout.sinks(timeline.hazard):
            if t <= deadlines[node]:
                graph.add_edge(base + node, sink, capacity=capacity)
    return int(nx.maximum_flow_value(graph, source, sink, flow_func=nx.algorithms.flow.dinitz))
