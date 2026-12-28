from __future__ import annotations

import hashlib
import heapq
import json
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from search_lab import (  # noqa: E402
    ALT_HEURISTIC,
    BASE_HEURISTIC,
    SearchReplay,
    alt_heuristic,
    astar_trace,
    euclidean_heuristic,
    get_landmark_index,
    make_heuristic,
    search,
)
from map_landmarks import get_map_landmarks  # noqa: E402
from traffic_core import (  # noqa: E402
    WEATHER_MAJOR_HIGHWAYS,
    WEATHER_ORDER,
    WEATHER_STATES,
    MapData,
    NoRouteError,
    Scenario,
    astar,
)


def dijkstra_distance(data: MapData, scenario: Scenario, source: int, target: int) -> float:
    dist: dict[int, float] = {int(source): 0.0}
    heap: list[tuple[float, int]] = [(0.0, int(source))]
    while heap:
        du, u = heapq.heappop(heap)
        if du != dist[u]:
            continue
        if u == int(target):
            return float(du)
        for edge_id in data.out_edges[u]:
            weight = scenario.edge_weight(edge_id)
            if weight is None:
                continue
            v = int(data.edge_v[edge_id])
            nd = du + float(weight)
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return math.inf


def state_digest(snapshot: dict) -> str:
    open_items = sorted(
        (
            int(node),
            round(float(record["g"]), 9),
            record["parent"],
            round(float(record["h"]), 9),
            round(float(record["f"]), 9),
        )
        for node, record in snapshot["open"].items()
    )
    closed_items = sorted(
        (
            int(node),
            round(float(record["g"]), 9),
            record["parent"],
            round(float(record["h"]), 9),
            round(float(record["f"]), 9),
            int(record["step"]),
        )
        for node, record in snapshot["closed"].items()
    )
    raw = repr((open_items, closed_items, tuple(snapshot["checked"]))).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


def make_synthetic(
    xy: list[tuple[float, float]],
    edges: list[tuple[int, int, float | None]],
    name: str,
) -> tuple[SimpleNamespace, SimpleNamespace]:
    node_count = len(xy)
    out_edges: list[list[int]] = [[] for _ in range(node_count)]
    for edge_id, (u, _v, _weight) in enumerate(edges):
        out_edges[u].append(edge_id)
    weights = [None if weight is None else float(weight) for _u, _v, weight in edges]
    data = SimpleNamespace(
        id=name,
        node_count=node_count,
        edge_count=len(edges),
        node_xy=np.asarray(xy, dtype=np.float64),
        out_edges=out_edges,
        edge_u=np.asarray([edge[0] for edge in edges], dtype=np.int32),
        edge_v=np.asarray([edge[1] for edge in edges], dtype=np.int32),
        edge_time=np.asarray([1.0 if w is None else w for w in weights], dtype=np.float64),
        edge_length=np.asarray([1.0 if w is None else w for w in weights], dtype=np.float64),
        max_speed_mps=1_000_000.0,
    )
    scenario = SimpleNamespace(edge_weight=lambda edge_id: weights[int(edge_id)])
    return data, scenario


class SearchLabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((ROOT / "maps" / "manifest.json").read_text(encoding="utf-8"))
        cls.loaded = {
            map_id: MapData(ROOT / "maps", metadata)
            for map_id, metadata in cls.manifest.items()
        }

    def sample_nodes(self, data: MapData) -> tuple[int, int]:
        source = data.nearest_node((0.0, 0.0))
        distances = np.hypot(
            data.node_xy[:, 0] - data.node_xy[source, 0],
            data.node_xy[:, 1] - data.node_xy[source, 1],
        )
        span = min(np.ptp(data.node_xy[:, 0]), np.ptp(data.node_xy[:, 1]))
        target = int(np.argmin(np.abs(distances - span * 0.32)))
        return source, target

    def assert_optimal_for_both(self, data: MapData, scenario: Scenario, source: int, target: int, label: str):
        expected = dijkstra_distance(data, scenario, source, target)
        landmark_index = get_landmark_index(data)
        for mode in (BASE_HEURISTIC, ALT_HEURISTIC):
            with self.subTest(label=label, heuristic=mode):
                result = search(
                    data,
                    scenario,
                    source,
                    target,
                    heuristic=mode,
                    landmark_index=landmark_index if mode == ALT_HEURISTIC else None,
                )
                if math.isinf(expected):
                    self.assertFalse(result["found"])
                    self.assertEqual(result["route_edges"], [])
                    continue
                self.assertTrue(result["found"])
                self.assertEqual(result["route_nodes"][0], source)
                self.assertEqual(result["route_nodes"][-1], target)
                self.assertAlmostEqual(result["time_s"], expected, places=5)
                route_cost = sum(
                    float(scenario.edge_weight(edge_id))
                    for edge_id in result["route_edges"]
                )
                self.assertAlmostEqual(route_cost, expected, places=5)

    def test_fast_search_matches_existing_astar_entry(self):
        for map_id, data in self.loaded.items():
            with self.subTest(map_id=map_id):
                scenario = Scenario(data)
                source, target = self.sample_nodes(data)
                original = astar(data, scenario, source, target)
                replicated = search(data, scenario, source, target, heuristic=BASE_HEURISTIC)
                self.assertEqual(replicated["route_edges"], original["route_edges"])
                self.assertEqual(replicated["expansion_order"], original["expansion_order"])
                self.assertAlmostEqual(replicated["time_s"], original["time_s"], places=6)

    def test_alt_heuristic_is_max_euclidean_and_consistent_on_every_free_flow_edge(self):
        for map_id, data in self.loaded.items():
            with self.subTest(map_id=map_id):
                source, target = self.sample_nodes(data)
                scenario = Scenario(data)
                index = get_landmark_index(data)
                self.assertGreaterEqual(len(index.landmarks), 3)
                self.assertLessEqual(len(index.landmarks), 5)
                self.assertEqual(len(set(index.landmarks)), len(index.landmarks))

                to_lm = index.to_landmark
                from_lm = index.from_landmark
                to_target = to_lm[:, target]
                from_target = from_lm[:, target]
                alt_vector = np.maximum(
                    0.0,
                    np.maximum(
                        to_lm - to_target[:, None],
                        from_target[:, None] - from_lm,
                    ).max(axis=0),
                )
                base_vector = (
                    np.hypot(
                        data.node_xy[:, 0] - data.node_xy[target, 0],
                        data.node_xy[:, 1] - data.node_xy[target, 1],
                    )
                    * 1000.0
                    / data.max_speed_mps
                )
                combined = np.maximum(base_vector, alt_vector)
                self.assertTrue(np.all(combined + 1e-12 >= base_vector))
                self.assertTrue(np.all(combined + 1e-12 >= alt_vector))
                self.assertLessEqual(float(combined[target]), 1e-9)

                alt_fn = alt_heuristic(data, target, index)
                base_fn = euclidean_heuristic(data, target)
                probe_nodes = set(range(0, data.node_count, max(1, data.node_count // 80)))
                probe_nodes.update(index.landmarks)
                probe_nodes.add(target)
                for node in probe_nodes:
                    self.assertAlmostEqual(alt_fn(node), float(combined[node]), places=8)
                    self.assertAlmostEqual(
                        alt_fn(node),
                        max(base_fn(node), float(alt_vector[node])),
                        places=8,
                    )

                edge_u = data.edge_u
                edge_v = data.edge_v
                free_time = data.edge_time
                # Consistency on every free-flow edge; congestion is non-negative
                # and closures only remove edges, so admissibility is preserved.
                margin = combined[edge_u] - free_time - combined[edge_v]
                self.assertLessEqual(float(margin.max()), 1e-6)

                # The heuristic does not depend on the mutable traffic scenario.
                before = alt_fn(source)
                edge = int(data.out_edges[source][0])
                scenario.set_road(int(data.edge_group[edge]), "accident")
                self.assertEqual(alt_fn(source), before)

    def test_curated_real_landmarks_exist_in_maps_and_are_used_by_alt(self):
        required = {
            "heu_harbin": {"索菲亚教堂", "哈尔滨工程大学", "哈尔滨工业大学", "太阳岛", "冰雪大世界"},
            "shanghai": {"人民广场", "外滩", "东方明珠", "豫园", "静安寺"},
            "paris": {"埃菲尔铁塔", "卢浮宫", "巴黎圣母院", "凯旋门", "蒙马特圣心堂"},
            "rio": {"拉帕拱门", "弗拉门戈公园", "糖面包山（乌尔卡）", "里约艺术博物馆", "明日博物馆"},
        }
        for map_id, data in self.loaded.items():
            with self.subTest(map_id=map_id):
                landmarks = get_map_landmarks(data)
                self.assertEqual(len(landmarks), 5)
                self.assertEqual({item.name for item in landmarks}, required[map_id])
                nodes = tuple(item.node for item in landmarks)
                self.assertEqual(len(set(nodes)), 5)
                self.assertEqual(get_landmark_index(data).landmarks, nodes)
                min_x, min_y, max_x, max_y = data.bounds
                for item in landmarks:
                    self.assertGreaterEqual(item.x, min_x)
                    self.assertLessEqual(item.x, max_x)
                    self.assertGreaterEqual(item.y, min_y)
                    self.assertLessEqual(item.y, max_y)
                    self.assertLessEqual(item.snap_m, 350)
                    actual = data.node_xy[item.node]
                    self.assertAlmostEqual(item.x, float(actual[0]), places=5)
                    self.assertAlmostEqual(item.y, float(actual[1]), places=5)
                    self.assertTrue(data.out_edges[item.node])

    def test_routes_match_dijkstra_under_mixed_congestion_accident_and_closures(self):
        for map_id, data in self.loaded.items():
            with self.subTest(map_id=map_id):
                scenario = Scenario(data)
                source, target = self.sample_nodes(data)
                baseline = search(data, scenario, source, target, heuristic=BASE_HEURISTIC)
                self.assertTrue(baseline["found"])
                self.assert_optimal_for_both(data, scenario, source, target, f"{map_id}:free")
                route = baseline["route_edges"]

                groups: list[int] = []
                for fraction in (0.25, 0.45, 0.65):
                    edge = route[min(len(route) - 1, int(len(route) * fraction))]
                    group = int(data.edge_group[edge])
                    if group not in groups:
                        groups.append(group)
                for group, state in zip(groups, ("congested", "accident", "slow")):
                    scenario.set_road(group, state)
                self.assert_optimal_for_both(data, scenario, source, target, f"{map_id}:mixed")

                current = search(data, scenario, source, target, heuristic=BASE_HEURISTIC)
                self.assertTrue(current["found"])
                current_route = current["route_edges"]
                closed_applied = False
                for fraction in (0.5, 0.35, 0.72, 0.2, 0.85, 0.6):
                    edge = current_route[min(len(current_route) - 1, int(len(current_route) * fraction))]
                    group = int(data.edge_group[edge])
                    saved_overrides = dict(scenario.road_overrides)
                    scenario.set_road(group, "closed")
                    probe = search(data, scenario, source, target, heuristic=ALT_HEURISTIC)
                    if probe["found"]:
                        closed_applied = True
                        break
                    scenario.road_overrides = saved_overrides
                    scenario._state_changed()
                self.assertTrue(closed_applied, f"{map_id}: no closure kept the route reachable")
                self.assert_optimal_for_both(data, scenario, source, target, f"{map_id}:mixed+closed")

                route_for_region = search(data, scenario, source, target, heuristic=BASE_HEURISTIC)["route_edges"]
                region_edge = route_for_region[len(route_for_region) // 3]
                geometry = data.group_geometry[int(data.edge_group[region_edge])]
                x, y = geometry.mean(axis=0)
                scenario.add_region((float(x - 0.4), float(y - 0.4), float(x + 0.4), float(y + 0.4)), "accident")
                self.assert_optimal_for_both(data, scenario, source, target, f"{map_id}:mixed+closed+region")

    def test_weather_layer_is_deterministic_undoable_and_keeps_clear_identity(self):
        data = self.loaded["heu_harbin"]
        scenario = Scenario(data)
        major_edge = next(
            edge for edge, highway in enumerate(data.edge_highway)
            if highway in WEATHER_MAJOR_HIGHWAYS
        )
        minor_edge = next(
            edge for edge, highway in enumerate(data.edge_highway)
            if highway not in WEATHER_MAJOR_HIGHWAYS
        )
        self.assertEqual(scenario.weather, "clear")
        base_major = scenario.edge_weight(major_edge)
        base_minor = scenario.edge_weight(minor_edge)
        self.assertEqual(base_major, float(data.edge_time[major_edge]))
        self.assertEqual(base_minor, float(data.edge_time[minor_edge]))

        closed_scenario = Scenario(data)
        group = int(data.edge_group[major_edge])
        closed_scenario.set_road(group, "closed")
        self.assertIsNone(closed_scenario.edge_weight(major_edge))
        for weather in WEATHER_ORDER:
            closed_scenario.set_weather(weather)
            self.assertIsNone(closed_scenario.edge_weight(major_edge))

        for weather in ("rain", "fog", "snow"):
            rule = WEATHER_STATES[weather]
            scenario.set_weather(weather)
            self.assertAlmostEqual(
                scenario.edge_weight(major_edge),
                base_major * rule.major_multiplier,
                places=6,
            )
            self.assertAlmostEqual(
                scenario.edge_weight(minor_edge),
                base_minor * rule.default_multiplier,
                places=6,
            )
            self.assertGreater(scenario.edge_weight(major_edge), base_major)
            self.assertGreater(scenario.edge_weight(minor_edge), base_minor)

        # The heuristic stays on free-flow costs, so weather only changes g.
        source, target = self.sample_nodes(data)
        index = get_landmark_index(data)
        heuristic = alt_heuristic(data, target, index)
        before = heuristic(source)
        scenario.set_weather("snow")
        self.assertEqual(heuristic(source), before)

        scenario.set_weather("rain")
        scenario.checkpoint()
        scenario.set_weather("snow")
        self.assertEqual(scenario.weather, "snow")
        self.assertTrue(scenario.undo())
        self.assertEqual(scenario.weather, "rain")
        snapshot = scenario.snapshot()
        scenario.set_weather("fog")
        scenario.restore(snapshot)
        self.assertEqual(scenario.weather, "rain")
        scenario.clear_all()
        self.assertEqual(scenario.weather, "clear")
        self.assertEqual(scenario.edge_weight(major_edge), base_major)
        self.assertEqual(scenario.edge_weight(minor_edge), base_minor)

    def test_routes_match_dijkstra_under_weather_and_traffic_combinations(self):
        for map_id, data in self.loaded.items():
            with self.subTest(map_id=map_id):
                scenario = Scenario(data)
                source, target = self.sample_nodes(data)
                baseline = search(data, scenario, source, target, heuristic=BASE_HEURISTIC)
                self.assertTrue(baseline["found"])
                route = baseline["route_edges"]
                groups: list[int] = []
                for fraction in (0.3, 0.65):
                    edge = route[min(len(route) - 1, int(len(route) * fraction))]
                    group = int(data.edge_group[edge])
                    if group not in groups:
                        groups.append(group)
                scenario.set_road(groups[0], "congested")
                if len(groups) > 1:
                    scenario.set_road(groups[1], "accident")
                for weather in ("rain", "fog", "snow"):
                    scenario.set_weather(weather)
                    self.assert_optimal_for_both(
                        data,
                        scenario,
                        source,
                        target,
                        f"{map_id}:{weather}+traffic",
                    )

    def _verify_replay_against_reference(
        self,
        data: MapData,
        scenario: Scenario,
        source: int,
        target: int,
        mode: str,
    ) -> None:
        index = get_landmark_index(data) if mode == ALT_HEURISTIC else None
        heuristic_fn = make_heuristic(data, target, mode, index)
        trace = astar_trace(data, scenario, source, target, heuristic=mode, landmark_index=index)
        replay = SearchReplay(data, trace)
        self.assertEqual(trace["expanded"], len(trace["steps"]))
        self.assertEqual(trace["steps"][-1]["index"], len(trace["steps"]))

        queue: list[tuple[float, int, int, float]] = [(float(heuristic_fn(source)), 0, int(source), 0.0)]
        g_score: dict[int, float] = {int(source): 0.0}
        parent_edge: dict[int, int] = {}
        closed_ref: dict[int, dict] = {}
        h_cache: dict[int, float] = {int(source): float(heuristic_fn(source))}
        counter = 0
        checkpoints: dict[int, str] = {0: state_digest(replay.state_snapshot())}

        def assert_same_state() -> None:
            expected_open = {
                node
                for node in g_score
                if node not in closed_ref
            }
            self.assertEqual(set(replay.open_best), expected_open)
            for node, record in replay.open_best.items():
                self.assertAlmostEqual(record["g"], g_score[node], places=8)
                edge = parent_edge.get(node)
                parent = int(data.edge_u[edge]) if edge is not None else None
                self.assertEqual(record["parent"], parent)
                self.assertEqual(record["parent_edge"], edge)
                self.assertAlmostEqual(record["h"], h_cache[node], places=8)
                self.assertAlmostEqual(record["f"], g_score[node] + h_cache[node], places=8)
            self.assertEqual(set(replay.closed), set(closed_ref))
            for node, record in replay.closed.items():
                reference = closed_ref[node]
                self.assertAlmostEqual(record["g"], reference["g"], places=8)
                self.assertEqual(record["parent"], reference["parent"])
                self.assertEqual(record["parent_edge"], reference["parent_edge"])
                self.assertAlmostEqual(record["h"], reference["h"], places=8)
                self.assertAlmostEqual(record["f"], reference["f"], places=8)
                self.assertEqual(record["step"], reference["step"])

        assert_same_state()
        while queue:
            valid = None
            while queue:
                f_value, order, node, entry_g = heapq.heappop(queue)
                if node in closed_ref:
                    continue
                if entry_g != g_score.get(node):
                    continue
                valid = (node, entry_g)
                break
            if valid is None:
                break
            node, entry_g = valid
            parent = parent_edge.get(node)
            closed_ref[node] = {
                "node": int(node),
                "parent": int(data.edge_u[parent]) if parent is not None else None,
                "parent_edge": int(parent) if parent is not None else None,
                "g": float(g_score[node]),
                "h": h_cache[node],
                "f": float(g_score[node] + h_cache[node]),
                "step": len(closed_ref) + 1,
            }
            is_target = node == target
            if not is_target:
                current_g = g_score[node]
                for edge_id in data.out_edges[node]:
                    weight = scenario.edge_weight(edge_id)
                    if weight is None:
                        continue
                    neighbor = int(data.edge_v[edge_id])
                    candidate = current_g + float(weight)
                    if candidate < g_score.get(neighbor, math.inf):
                        g_score[neighbor] = candidate
                        parent_edge[neighbor] = int(edge_id)
                        counter += 1
                        if neighbor not in h_cache:
                            h_cache[neighbor] = float(heuristic_fn(neighbor))
                        heapq.heappush(
                            queue,
                            (candidate + h_cache[neighbor], counter, neighbor, candidate),
                        )
            applied = replay.forward()
            self.assertIsNotNone(applied)
            self.assertEqual(applied["node"], node)
            assert_same_state()
            step_index = replay.current_index
            if step_index % 25 == 0 or applied.get("skipped_stale"):
                checkpoints[step_index] = state_digest(replay.state_snapshot())
            if is_target:
                break

        self.assertEqual(replay.total_steps, len(closed_ref))
        self.assertTrue(replay.is_complete)
        self.assertEqual(replay.found, target in closed_ref)
        self.assertEqual(replay.result["expansion_order"], list(closed_ref))
        checkpoints[replay.total_steps] = state_digest(replay.state_snapshot())

        # Rewind every step and check exact restoration at dense checkpoints.
        for target_index in range(replay.total_steps, -1, -1):
            self.assertEqual(replay.current_index, target_index)
            if target_index in checkpoints:
                self.assertEqual(state_digest(replay.state_snapshot()), checkpoints[target_index])
            if target_index > 0:
                replay.back()
        self.assertFalse(replay.is_complete)
        # Advance every step again and confirm the same states are reproduced.
        for target_index in range(1, replay.total_steps + 1):
            replay.forward()
            self.assertEqual(replay.current_index, target_index)
            if target_index in checkpoints:
                self.assertEqual(state_digest(replay.state_snapshot()), checkpoints[target_index])

    def test_replay_matches_real_search_open_closed_g_and_parent(self):
        cases = (
            ("rio", BASE_HEURISTIC),
            ("rio", ALT_HEURISTIC),
            ("shanghai", ALT_HEURISTIC),
        )
        for map_id, mode in cases:
            with self.subTest(map_id=map_id, heuristic=mode):
                data = self.loaded[map_id]
                scenario = Scenario(data)
                source, target = self.sample_nodes(data)
                self._verify_replay_against_reference(data, scenario, source, target, mode)

    def test_stale_queue_items_parallel_edges_rewind_forward_and_directed_one_way(self):
        # 0=S, 1=A, 2=B, 3=T.  S->B costs 10, but S->A->B decreases B to 2.
        # The old S->B entry stays in the heap and is skipped as a closed old item.
        xy = [(0.0, 0.0), (0.0001, 0.0), (0.0002, 0.0), (0.0003, 0.0)]
        edges = [(0, 2, 10.0), (0, 1, 1.0), (1, 2, 1.0), (2, 3, 20.0)]
        data, scenario = make_synthetic(xy, edges, "synthetic_stale")
        result = astar_trace(data, scenario, 0, 3, heuristic=BASE_HEURISTIC)
        self.assertTrue(result["found"])
        self.assertEqual(result["route_edges"], [1, 2, 3])
        self.assertEqual(result["route_nodes"], [0, 1, 2, 3])
        self.assertAlmostEqual(result["time_s"], 22.0)
        stale_step = next(step for step in result["steps"] if step["skipped_stale"])
        self.assertEqual(stale_step["index"], 4)
        self.assertEqual(stale_step["skipped_stale"][0]["node"], 2)
        self.assertEqual(stale_step["skipped_stale"][0]["reason"], "closed")
        self.assertTrue(any(
            update["action"] == "decrease"
            for step in result["steps"]
            for update in step["updates"]
        ))

        replay = SearchReplay(data, result)
        replay.go_to(1)
        self.assertEqual(replay.open_best[2]["g"], 10.0)
        replay.go_to(2)
        self.assertEqual(set(replay.open_best), {2})
        self.assertEqual(replay.open_best[2]["g"], 2.0)
        self.assertEqual(replay.open_best[2]["parent"], 1)
        replay.go_to(4)
        self.assertEqual(replay.current_step["node"], 3)
        self.assertEqual(len(replay.current_step["skipped_stale"]), 1)
        self.assertEqual(replay.closed_order, [0, 1, 2, 3])
        self.assertEqual(replay.top_open(5), [])
        replay.back()
        self.assertEqual(set(replay.open_best), {3})
        replay.forward()
        self.assertEqual(replay.top_open(5), [])

        # Two parallel directed edges 0->1; only the cheaper one may be used.
        parallel_data, parallel_scenario = make_synthetic(
            [(0.0, 0.0), (0.0002, 0.0)],
            [(0, 1, 10.0), (0, 1, 2.0)],
            "synthetic_parallel",
        )
        parallel = astar_trace(parallel_data, parallel_scenario, 0, 1)
        self.assertEqual(parallel["route_edges"], [1])
        self.assertAlmostEqual(parallel["time_s"], 2.0)
        first_step = parallel["steps"][0]
        self.assertEqual([item["action"] for item in first_step["edges"]], ["add", "decrease"])
        parallel_replay = SearchReplay(parallel_data, parallel)
        parallel_replay.forward()
        self.assertEqual(set(parallel_replay.open_best), {1})
        self.assertEqual(parallel_replay.open_best[1]["parent_edge"], 1)
        self.assertAlmostEqual(parallel_replay.open_best[1]["g"], 2.0)

        # One-way chain 0->1->2 is routable forward but not backward.
        one_way, one_way_scenario = make_synthetic(
            [(0.0, 0.0), (0.0001, 0.0), (0.0002, 0.0)],
            [(0, 1, 1.0), (1, 2, 1.0)],
            "synthetic_one_way",
        )
        forward = astar_trace(one_way, one_way_scenario, 0, 2)
        self.assertTrue(forward["found"])
        self.assertEqual(forward["route_nodes"], [0, 1, 2])
        backward = astar_trace(one_way, one_way_scenario, 2, 0)
        self.assertFalse(backward["found"])
        self.assertEqual(backward["route_edges"], [])
        self.assertEqual(backward["expansion_order"], [2])
        backward_replay = SearchReplay(one_way, backward)
        backward_replay.forward()
        self.assertTrue(backward_replay.is_complete)
        self.assertFalse(backward_replay.route_visible)

        # Unreachable target: replay still completes every reachable expansion.
        unreachable, unreachable_scenario = make_synthetic(
            [(0.0, 0.0), (0.0001, 0.0), (0.0002, 0.0)],
            [(0, 1, 1.0)],
            "synthetic_unreachable",
        )
        failed = astar_trace(unreachable, unreachable_scenario, 0, 2)
        self.assertFalse(failed["found"])
        self.assertEqual(failed["expansion_order"], [0, 1])
        failed_replay = SearchReplay(unreachable, failed)
        failed_replay.go_to(failed_replay.total_steps)
        self.assertTrue(failed_replay.is_complete)
        self.assertFalse(failed_replay.route_visible)
        self.assertEqual(failed_replay.closed_order, [0, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)

