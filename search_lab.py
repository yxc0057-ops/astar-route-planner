"""Step-recording A*, ALT landmarks and incremental replay for the demo.

The existing ``traffic_core.astar`` entry stays unchanged and continues to
serve automatic rerouting without collecting a replay log.  This module adds
the separately opt-in algorithm-demo flow.
"""

from __future__ import annotations

import heapq
import math
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from map_landmarks import curated_landmark_nodes
from traffic_core import MapData, Scenario


BASE_HEURISTIC = "base"
ALT_HEURISTIC = "alt"
LANDMARK_COUNT = 5


def normalize_heuristic(mode: str) -> str:
    key = str(mode).strip().lower()
    if key in (BASE_HEURISTIC, "euclidean", "基础"):
        return BASE_HEURISTIC
    if key in (ALT_HEURISTIC, "landmark"):
        return ALT_HEURISTIC
    raise ValueError(f"Unknown heuristic mode: {mode}")


def euclidean_heuristic(data: MapData, target: int) -> Callable[[int], float]:
    """The original free-flow Euclidean lower bound, in seconds."""
    target_x, target_y = data.node_xy[target]
    speed = data.max_speed_mps
    xy = data.node_xy

    def heuristic(node: int) -> float:
        dx = float(xy[node, 0] - target_x)
        dy = float(xy[node, 1] - target_y)
        return math.hypot(dx, dy) * 1000.0 / speed

    return heuristic


@dataclass(frozen=True)
class LandmarkIndex:
    map_id: str
    landmarks: tuple[int, ...]
    to_landmark: np.ndarray
    from_landmark: np.ndarray
    build_ms: float
    cached: bool = False


_LANDMARK_CACHE: dict[tuple[str, int, int, int], LandmarkIndex] = {}
_LANDMARK_LOCKS: dict[tuple[str, int, int, int], threading.Lock] = {}
_LANDMARK_LOCKS_GUARD = threading.Lock()


def clear_landmark_cache() -> None:
    _LANDMARK_CACHE.clear()


def _select_landmarks(data: MapData, count: int) -> tuple[int, ...]:
    """Use curated real landmarks for bundled maps; fallback to spread nodes."""
    curated = curated_landmark_nodes(data)
    if curated:
        if count >= len(curated):
            return curated
        return curated[: max(1, int(count))]
    n = data.node_count
    if n == 0:
        return ()
    count = min(count, n)
    pts = np.asarray(data.node_xy, dtype=np.float64)
    has_out = np.fromiter((len(edges) > 0 for edges in data.out_edges), dtype=bool, count=n)
    valid = has_out if bool(has_out.any()) else np.ones(n, dtype=bool)
    center = np.median(pts[valid], axis=0)
    d_center = np.hypot(pts[:, 0] - center[0], pts[:, 1] - center[1])
    d_center[~valid] = -1.0
    first = int(np.argmax(d_center))
    chosen = [first]
    min_d2 = (pts[:, 0] - pts[first, 0]) ** 2 + (pts[:, 1] - pts[first, 1]) ** 2
    min_d2[~valid] = -1.0
    while len(chosen) < count:
        nxt = int(np.argmax(min_d2))
        if min_d2[nxt] < 0 or nxt in chosen:
            candidates = [i for i in np.flatnonzero(valid) if int(i) not in chosen]
            if not candidates:
                break
            nxt = int(candidates[0])
        chosen.append(nxt)
        d2 = (pts[:, 0] - pts[nxt, 0]) ** 2 + (pts[:, 1] - pts[nxt, 1]) ** 2
        min_d2 = np.minimum(min_d2, d2)
        min_d2[~valid] = -1.0
        min_d2[np.asarray(chosen, dtype=int)] = -1.0
    return tuple(int(node) for node in chosen)


def _dijkstra_forward_free(data: MapData, source: int) -> np.ndarray:
    n = data.node_count
    dist = np.full(n, np.inf, dtype=np.float64)
    dist[source] = 0.0
    heap: list[tuple[float, int]] = [(0.0, int(source))]
    pop = heapq.heappop
    push = heapq.heappush
    edge_time = data.edge_time
    edge_v = data.edge_v
    out_edges = data.out_edges
    while heap:
        du, u = pop(heap)
        if du > dist[u]:
            continue
        for edge_id in out_edges[u]:
            v = int(edge_v[edge_id])
            nd = du + float(edge_time[edge_id])
            if nd < dist[v]:
                dist[v] = nd
                push(heap, (nd, v))
    return dist


def _incoming_edges(data: MapData) -> list[list[int]]:
    cached = getattr(data, "_search_lab_in_edges", None)
    if cached is not None and len(cached) == data.node_count:
        return cached
    incoming: list[list[int]] = [[] for _ in range(data.node_count)]
    edge_v = data.edge_v
    for edge_id in range(data.edge_count):
        incoming[int(edge_v[edge_id])].append(edge_id)
    setattr(data, "_search_lab_in_edges", incoming)
    return incoming


def _dijkstra_reverse_free(data: MapData, source: int) -> np.ndarray:
    """Distance from every node *to* ``source`` on the free-flow graph."""
    n = data.node_count
    dist = np.full(n, np.inf, dtype=np.float64)
    dist[source] = 0.0
    heap: list[tuple[float, int]] = [(0.0, int(source))]
    pop = heapq.heappop
    push = heapq.heappush
    edge_time = data.edge_time
    edge_u = data.edge_u
    incoming = _incoming_edges(data)
    while heap:
        du, u = pop(heap)
        if du > dist[u]:
            continue
        for edge_id in incoming[u]:
            v = int(edge_u[edge_id])
            nd = du + float(edge_time[edge_id])
            if nd < dist[v]:
                dist[v] = nd
                push(heap, (nd, v))
    return dist


def build_landmark_index(data: MapData, count: int = LANDMARK_COUNT) -> LandmarkIndex:
    """Precompute free-flow distances to/from a small set of landmarks."""
    started = time.perf_counter()
    landmarks = _select_landmarks(data, count)
    k = len(landmarks)
    to_landmark = np.empty((k, data.node_count), dtype=np.float64)
    from_landmark = np.empty((k, data.node_count), dtype=np.float64)
    for row, landmark in enumerate(landmarks):
        to_landmark[row] = _dijkstra_reverse_free(data, landmark)
        from_landmark[row] = _dijkstra_forward_free(data, landmark)
    return LandmarkIndex(
        map_id=str(data.id),
        landmarks=landmarks,
        to_landmark=to_landmark,
        from_landmark=from_landmark,
        build_ms=(time.perf_counter() - started) * 1000.0,
    )


def get_landmark_index(data: MapData, count: int = LANDMARK_COUNT) -> LandmarkIndex:
    key = (str(data.id), data.node_count, data.edge_count, int(count))
    cached = _LANDMARK_CACHE.get(key)
    if cached is not None:
        return cached
    with _LANDMARK_LOCKS_GUARD:
        lock = _LANDMARK_LOCKS.setdefault(key, threading.Lock())
    with lock:
        cached = _LANDMARK_CACHE.get(key)
        if cached is not None:
            return cached
        index = build_landmark_index(data, count)
        stored = LandmarkIndex(
            map_id=index.map_id,
            landmarks=index.landmarks,
            to_landmark=index.to_landmark,
            from_landmark=index.from_landmark,
            build_ms=index.build_ms,
            cached=True,
        )
        _LANDMARK_CACHE[key] = stored
        return stored


def alt_heuristic(
    data: MapData,
    target: int,
    landmark_index: LandmarkIndex | None = None,
) -> Callable[[int], float]:
    """Return ``max(Euclidean, ALT landmark lower bounds)`` in seconds."""
    if landmark_index is None:
        landmark_index = get_landmark_index(data)
    euclidean = euclidean_heuristic(data, target)
    to_rows = landmark_index.to_landmark.tolist()
    from_rows = landmark_index.from_landmark.tolist()
    k = len(landmark_index.landmarks)
    to_target = [to_rows[i][target] for i in range(k)]
    from_target = [from_rows[i][target] for i in range(k)]

    def heuristic(node: int) -> float:
        best = euclidean(node)
        for i in range(k):
            dn = to_rows[i][node]
            dt = to_target[i]
            if math.isfinite(dn) and math.isfinite(dt):
                candidate = dn - dt
                if candidate > best:
                    best = candidate
            ln = from_rows[i][node]
            lt = from_target[i]
            if math.isfinite(ln) and math.isfinite(lt):
                candidate = lt - ln
                if candidate > best:
                    best = candidate
        return best

    return heuristic


def make_heuristic(
    data: MapData,
    target: int,
    mode: str = BASE_HEURISTIC,
    landmark_index: LandmarkIndex | None = None,
) -> Callable[[int], float]:
    normalized = normalize_heuristic(mode)
    if normalized == ALT_HEURISTIC:
        return alt_heuristic(data, target, landmark_index)
    return euclidean_heuristic(data, target)


def _open_record(
    data: MapData,
    node: int,
    g_value: float,
    h_value: float,
    parent_edge: int | None,
    order: int,
) -> dict:
    parent = int(data.edge_u[parent_edge]) if parent_edge is not None else None
    return {
        "node": int(node),
        "parent": parent,
        "parent_edge": int(parent_edge) if parent_edge is not None else None,
        "g": float(g_value),
        "h": float(h_value),
        "f": float(g_value + h_value),
        "order": int(order),
    }


def search(
    data: MapData,
    scenario: Scenario,
    source: int,
    target: int,
    *,
    heuristic: str = BASE_HEURISTIC,
    landmark_index: LandmarkIndex | None = None,
    trace: bool = False,
) -> dict:
    """Run A* and optionally return compact per-expansion deltas.

    Each step expands exactly one valid queue pop, adds that node to Closed,
    then checks every outgoing edge.  Stale duplicate heap items that were
    skipped immediately before that pop are recorded on the same step.  The
    replay deltas contain only changed nodes/edges, never full table copies.
    """
    mode = normalize_heuristic(heuristic)
    if mode == ALT_HEURISTIC and landmark_index is None:
        landmark_index = get_landmark_index(data)
    heuristic_fn = make_heuristic(data, target, mode, landmark_index)

    started = time.perf_counter()

    h_source = float(heuristic_fn(source))
    initial_open = _open_record(data, source, 0.0, h_source, None, 0)
    counter = 0
    queue: list[tuple[float, int, int, float]] = [(h_source, counter, int(source), 0.0)]
    g_score: dict[int, float] = {int(source): 0.0}
    parent_edge: dict[int, int] = {}
    best_order: dict[int, int] = {int(source): 0} if trace else {}
    closed: set[int] = set()
    closed_order: list[int] = []
    expansion_order: list[int] = []
    steps: list[dict] = []
    stale_total = 0
    trailing_stale: list[dict] = []

    pop_heap = heapq.heappop
    push_heap = heapq.heappush
    edge_v = data.edge_v
    edge_u = data.edge_u
    out_edges = data.out_edges

    while queue:
        skipped: list[dict] | None = [] if trace else None
        found_current = False
        current = -1
        entry_g = 0.0
        entry_f = 0.0
        entry_order = 0
        while queue:
            entry_f, entry_order, current, entry_g = pop_heap(queue)
            if current in closed:
                if skipped is not None:
                    skipped.append(
                        {
                            "node": int(current),
                            "g": float(entry_g),
                            "f": float(entry_f),
                            "order": int(entry_order),
                            "reason": "closed",
                        }
                    )
                continue
            current_g = g_score.get(current)
            if current_g is None or entry_g != current_g:
                if skipped is not None:
                    skipped.append(
                        {
                            "node": int(current),
                            "g": float(entry_g),
                            "f": float(entry_f),
                            "order": int(entry_order),
                            "reason": "superseded",
                        }
                    )
                continue
            found_current = True
            break
        if not found_current:
            if skipped:
                trailing_stale.extend(skipped)
                stale_total += len(skipped)
            break

        if skipped:
            stale_total += len(skipped)
        closed.add(current)
        closed_order.append(current)
        expansion_order.append(current)
        g_value = float(g_score[current])
        h_value = float(heuristic_fn(current))
        step: dict | None = None
        if trace:
            parent_ed = parent_edge.get(current)
            parent_node = int(edge_u[parent_ed]) if parent_ed is not None else None
            closed_record = {
                "node": int(current),
                "parent": parent_node,
                "parent_edge": int(parent_ed) if parent_ed is not None else None,
                "g": g_value,
                "h": h_value,
                "f": g_value + h_value,
                "step": len(steps) + 1,
            }
            step = {
                "index": len(steps) + 1,
                "node": int(current),
                "parent": parent_node,
                "parent_edge": int(parent_ed) if parent_ed is not None else None,
                "g": g_value,
                "h": h_value,
                "f": g_value + h_value,
                "skipped_stale": skipped,
                "edges": [],
                "updates": [],
                "closed_record": closed_record,
                "is_target": bool(current == target),
            }

        if current == target:
            if step is not None:
                steps.append(step)
            break

        for edge_id in out_edges[current]:
            neighbor = int(edge_v[edge_id])
            weight = scenario.edge_weight(edge_id)
            if weight is None:
                if step is not None:
                    step["edges"].append(
                        {
                            "edge_id": int(edge_id),
                            "to": neighbor,
                            "weight": None,
                            "old_g": g_score.get(neighbor),
                            "candidate_g": None,
                            "action": "blocked",
                        }
                    )
                continue
            candidate = g_value + float(weight)
            old_g = g_score.get(neighbor)
            if old_g is None or candidate < old_g:
                action = "add" if old_g is None else "decrease"
                old_open = None
                if trace and old_g is not None and neighbor not in closed:
                    old_order = best_order.get(neighbor, 0)
                    old_h = float(heuristic_fn(neighbor))
                    old_open = _open_record(
                        data,
                        neighbor,
                        old_g,
                        old_h,
                        parent_edge.get(neighbor),
                        old_order,
                    )
                g_score[neighbor] = candidate
                parent_edge[neighbor] = int(edge_id)
                counter += 1
                if trace:
                    best_order[neighbor] = counter
                new_h = float(heuristic_fn(neighbor))
                new_f = candidate + new_h
                push_heap(queue, (new_f, counter, neighbor, candidate))
                if step is not None:
                    new_record = _open_record(
                        data,
                        neighbor,
                        candidate,
                        new_h,
                        int(edge_id),
                        counter,
                    )
                    step["edges"].append(
                        {
                            "edge_id": int(edge_id),
                            "to": neighbor,
                            "weight": float(weight),
                            "old_g": None if old_g is None else float(old_g),
                            "candidate_g": float(candidate),
                            "action": action,
                            "h": new_h,
                            "f": new_f,
                        }
                    )
                    step["updates"].append(
                        {
                            "node": neighbor,
                            "edge": int(edge_id),
                            "action": action,
                            "old_g": None if old_g is None else float(old_g),
                            "new_g": float(candidate),
                            "old": old_open,
                            "new": new_record if neighbor not in closed else None,
                        }
                    )
            elif step is not None:
                step["edges"].append(
                    {
                        "edge_id": int(edge_id),
                        "to": neighbor,
                        "weight": float(weight),
                        "old_g": float(old_g),
                        "candidate_g": float(candidate),
                        "action": "no_improve",
                    }
                )
        if step is not None:
            steps.append(step)

    found = target in closed
    route_edges: list[int] = []
    route_nodes: list[int] = []
    if found:
        route_nodes = [int(target)]
        node = int(target)
        while node != source:
            edge_id = parent_edge[node]
            route_edges.append(int(edge_id))
            node = int(edge_u[edge_id])
            route_nodes.append(node)
        route_edges.reverse()
        route_nodes.reverse()

    runtime_ms = (time.perf_counter() - started) * 1000.0
    length_m = float(sum(float(data.edge_length[edge]) for edge in route_edges))
    time_s = float(
        sum((scenario.edge_weight(edge) or 0.0) for edge in route_edges)
    )
    result: dict = {
        "found": bool(found),
        "route_edges": route_edges,
        "route_nodes": route_nodes,
        "expansion_order": [int(node) for node in expansion_order],
        "expanded": len(expansion_order),
        "length_m": length_m,
        "time_s": time_s,
        "runtime_ms": runtime_ms,
        "heuristic": mode,
        "landmarks": tuple(int(x) for x in landmark_index.landmarks) if mode == ALT_HEURISTIC and landmark_index else (),
    }
    if trace:
        result.update(
            {
                "steps": steps,
                "initial_open": initial_open,
                "stale_skips_total": int(stale_total),
                "trailing_stale_skips": trailing_stale,
            }
        )
    return result


def astar_trace(
    data: MapData,
    scenario: Scenario,
    source: int,
    target: int,
    *,
    heuristic: str = BASE_HEURISTIC,
    landmark_index: LandmarkIndex | None = None,
) -> dict:
    """Convenience wrapper returning the full replayable A* result."""
    return search(
        data,
        scenario,
        source,
        target,
        heuristic=heuristic,
        landmark_index=landmark_index,
        trace=True,
    )


class SearchReplay:
    """Incremental Open/Closed replay state with one-step undo checkpoints.

    Moving forward applies only the changed nodes/edges of one step; moving
    backward restores only those entries from compact per-step checkpoints.
    Full Open/Closed dictionaries are never copied per step.
    """

    def __init__(self, data: MapData, result: dict):
        self.data = data
        self.result = result
        self.steps: list[dict] = list(result.get("steps", []))
        self.total_steps = len(self.steps)
        self.current_index = 0
        initial = result["initial_open"]
        self.initial_open = dict(initial)
        self.open_best: dict[int, dict] = {int(initial["node"]): dict(initial)}
        self.closed: dict[int, dict] = {}
        self.closed_order: list[int] = []
        self.checked_counts: dict[int, int] = {}
        self._tree_edge_counts: dict[int, int] = {}
        if initial.get("parent_edge") is not None:
            self._adjust_tree_edge(int(initial["parent_edge"]), 1)
        self._undo_stack: list[dict] = []
        self._version = 0
        self._top_cache: dict[int, list[dict]] = {}
        self._recent_cache: dict[int, list[dict]] = {}

    @property
    def is_complete(self) -> bool:
        return self.current_index == self.total_steps

    @property
    def found(self) -> bool:
        return bool(self.result.get("found", False))

    @property
    def route_visible(self) -> bool:
        return self.is_complete and self.found

    @property
    def current_step(self) -> dict | None:
        if self.current_index <= 0:
            return None
        return self.steps[self.current_index - 1]

    @property
    def current_record(self) -> dict:
        if self.current_index <= 0:
            return dict(self.initial_open)
        return self.closed[self.current_step["node"]]

    @property
    def current_node(self) -> int:
        if self.current_index <= 0:
            return int(self.initial_open["node"])
        return int(self.current_step["node"])

    @property
    def open_count(self) -> int:
        return len(self.open_best)

    @property
    def closed_count(self) -> int:
        return len(self.closed)

    @property
    def checked_count(self) -> int:
        return len(self.checked_counts)

    def _adjust_tree_edge(self, edge_id: int, delta: int) -> None:
        new_count = self._tree_edge_counts.get(edge_id, 0) + delta
        if new_count > 0:
            self._tree_edge_counts[edge_id] = new_count
        else:
            self._tree_edge_counts.pop(edge_id, None)

    def _touch(self) -> None:
        self._version += 1
        self._top_cache.clear()
        self._recent_cache.clear()

    def _apply_step(self, step: dict) -> dict:
        node = int(step["node"])
        popped = self.open_best.pop(node, None)
        if popped is not None and popped.get("parent_edge") is not None:
            self._adjust_tree_edge(int(popped["parent_edge"]), -1)

        closed_record = dict(step["closed_record"])
        self.closed[node] = closed_record
        self.closed_order.append(node)
        if closed_record.get("parent_edge") is not None:
            self._adjust_tree_edge(int(closed_record["parent_edge"]), 1)

        undo_updates: list[tuple[int, dict | None, bool]] = []
        for update in step.get("updates", []):
            target = int(update["node"])
            old = self.open_best.get(target)
            if target in self.closed:
                undo_updates.append((target, old, False))
                continue
            new = update.get("new")
            if old is not None and old.get("parent_edge") is not None:
                self._adjust_tree_edge(int(old["parent_edge"]), -1)
            if new is not None:
                record = dict(new)
                self.open_best[target] = record
                if record.get("parent_edge") is not None:
                    self._adjust_tree_edge(int(record["parent_edge"]), 1)
            else:
                self.open_best.pop(target, None)
            undo_updates.append((target, old, True))

        touched_edges: list[int] = []
        for edge_result in step.get("edges", []):
            edge_id = int(edge_result["edge_id"])
            touched_edges.append(edge_id)
            self.checked_counts[edge_id] = self.checked_counts.get(edge_id, 0) + 1

        self.current_index += 1
        self._touch()
        return {
            "popped": popped,
            "closed": closed_record,
            "updates": undo_updates,
            "checked": touched_edges,
        }

    def _undo_step(self, node: int, undo: dict) -> None:
        for edge_id in reversed(undo["checked"]):
            count = self.checked_counts.get(edge_id, 0) - 1
            if count > 0:
                self.checked_counts[edge_id] = count
            else:
                self.checked_counts.pop(edge_id, None)

        for target, old, changed in reversed(undo["updates"]):
            if not changed:
                continue
            current = self.open_best.pop(target, None)
            if current is not None and current.get("parent_edge") is not None:
                self._adjust_tree_edge(int(current["parent_edge"]), -1)
            if old is not None:
                self.open_best[target] = old
                if old.get("parent_edge") is not None:
                    self._adjust_tree_edge(int(old["parent_edge"]), 1)

        removed_closed = self.closed.pop(node, None)
        if removed_closed is not None and removed_closed.get("parent_edge") is not None:
            self._adjust_tree_edge(int(removed_closed["parent_edge"]), -1)
        if self.closed_order and self.closed_order[-1] == node:
            self.closed_order.pop()
        elif node in self.closed_order:
            self.closed_order.remove(node)

        popped = undo["popped"]
        if popped is not None:
            self.open_best[node] = popped
            if popped.get("parent_edge") is not None:
                self._adjust_tree_edge(int(popped["parent_edge"]), 1)

        self.current_index -= 1
        self._touch()

    def forward(self) -> dict | None:
        if self.current_index >= self.total_steps:
            return None
        step = self.steps[self.current_index]
        undo = self._apply_step(step)
        self._undo_stack.append(undo)
        return step

    def back(self) -> dict | None:
        if self.current_index <= 0:
            return None
        undo = self._undo_stack.pop()
        node = int(self.steps[self.current_index - 1]["node"])
        self._undo_step(node, undo)
        return self.current_step

    def go_to(self, index: int) -> int:
        target_index = max(0, min(int(index), self.total_steps))
        while self.current_index < target_index:
            self.forward()
        while self.current_index > target_index:
            self.back()
        return self.current_index

    def top_open(self, limit: int = 10) -> list[dict]:
        cached = self._top_cache.get(limit)
        if cached is not None:
            return cached
        best = heapq.nsmallest(
            limit,
            self.open_best.values(),
            key=lambda record: (record["f"], record.get("order", 0), record["node"]),
        )
        self._top_cache[limit] = best
        return best

    def recent_closed(self, limit: int = 10) -> list[dict]:
        cached = self._recent_cache.get(limit)
        if cached is not None:
            return cached
        if limit <= 0:
            return []
        nodes = self.closed_order[-limit:]
        recent = [self.closed[node] for node in reversed(nodes)]
        self._recent_cache[limit] = recent
        return recent

    def tree_edges(self) -> list[int]:
        return list(self._tree_edge_counts.keys())

    def checked_edges(self) -> list[int]:
        return list(self.checked_counts.keys())

    def active_branch_edges(self) -> list[int]:
        if self.current_index <= 0:
            return []
        node: int | None = self.current_node
        seen: set[int] = set()
        branch: list[int] = []
        while node is not None and node not in seen:
            seen.add(node)
            record = self.closed.get(node)
            if record is None:
                record = self.open_best.get(node)
            if record is None:
                break
            parent_edge = record.get("parent_edge")
            parent = record.get("parent")
            if parent_edge is None or parent is None:
                break
            branch.append(int(parent_edge))
            node = int(parent)
        branch.reverse()
        return branch

    def state_snapshot(self) -> dict:
        """Small copy of the current tables for verification/tests."""
        return {
            "open": {node: dict(record) for node, record in self.open_best.items()},
            "closed": {node: dict(record) for node, record in self.closed.items()},
            "closed_order": list(self.closed_order),
            "checked": sorted(self.checked_counts),
        }

