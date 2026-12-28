"""Offline map data, traffic rules and A* routing for the interactive demo."""

from __future__ import annotations

import copy
import gzip
import heapq
import math
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, box


@dataclass(frozen=True)
class TrafficRule:
    key: str
    label: str
    color: str
    multiplier: float = 1.0
    delay_s: float = 0.0
    blocked: bool = False


TRAFFIC_STATES: dict[str, TrafficRule] = {
    "normal": TrafficRule("normal", "正常", "#32a56b"),
    "slow": TrafficRule("slow", "缓行", "#f2b134", 1.6),
    "congested": TrafficRule("congested", "拥堵", "#ed7d31", 2.8),
    "accident": TrafficRule("accident", "事故", "#d73c4c", 2.0, 480.0),
    "closed": TrafficRule("closed", "封闭", "#263238", blocked=True),
}
STATE_ORDER = ("normal", "slow", "congested", "accident", "closed")


@dataclass(frozen=True)
class WeatherRule:
    key: str
    label: str
    color: str
    default_multiplier: float = 1.0
    major_multiplier: float = 1.0


# Weather is a deterministic global risk boundary layered on top of traffic.
# Clear weather is exactly the original behaviour (multiplier 1.0).
WEATHER_STATES: dict[str, WeatherRule] = {
    "clear": WeatherRule("clear", "晴", "#3f7f9f", 1.0, 1.0),
    "rain": WeatherRule("rain", "雨", "#35638c", 1.15, 1.22),
    "fog": WeatherRule("fog", "大雾", "#697b87", 1.20, 1.32),
    "snow": WeatherRule("snow", "冰雪", "#4b8da8", 1.40, 1.55),
}
WEATHER_ORDER = ("clear", "rain", "fog", "snow")
WEATHER_MAJOR_HIGHWAYS = frozenset(
    {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link"}
)


class NoRouteError(RuntimeError):
    pass


class MapData:
    """A compact, pre-projected bundled map."""

    def __init__(self, map_dir: Path, metadata: dict):
        self.meta = dict(metadata)
        self.id = self.meta["id"]
        source = map_dir / self.meta["file"]
        if self.meta.get("format") == "graphml":
            arrays = self._graphml_arrays(source)
        else:
            with gzip.open(source, "rb") as stream:
                arrays = pickle.load(stream)

        self.node_xy = np.asarray(arrays["node_xy"], dtype=np.float64)
        self.edge_u = np.asarray(arrays["edge_u"], dtype=np.int32)
        self.edge_v = np.asarray(arrays["edge_v"], dtype=np.int32)
        self.edge_length = np.asarray(arrays["edge_length"], dtype=np.float64)
        self.edge_time = np.asarray(arrays["edge_time"], dtype=np.float64)
        self.edge_speed = np.asarray(arrays["edge_speed"], dtype=np.float64)
        self.edge_group = np.asarray(arrays["edge_group"], dtype=np.int32)
        self.geom_xy = np.asarray(arrays["geom_xy"], dtype=np.float64)
        self.geom_offsets = np.asarray(arrays["geom_offsets"], dtype=np.int32)
        self.edge_highway = [str(item) for item in arrays["edge_highway"]]
        self.edge_name = [str(item) for item in arrays["edge_name"]]

        self.node_count = len(self.node_xy)
        self.edge_count = len(self.edge_u)
        self.group_count = int(self.edge_group.max()) + 1 if self.edge_count else 0
        self.out_edges: list[list[int]] = [[] for _ in range(self.node_count)]
        for edge_id, node in enumerate(self.edge_u):
            self.out_edges[int(node)].append(edge_id)

        self.edge_geoms = [
            self.geom_xy[self.geom_offsets[i] : self.geom_offsets[i + 1]]
            for i in range(self.edge_count)
        ]
        self.group_edges: list[list[int]] = [[] for _ in range(self.group_count)]
        for edge_id, group in enumerate(self.edge_group):
            self.group_edges[int(group)].append(edge_id)

        self.group_geometry: list[np.ndarray] = []
        self.group_bbox = np.empty((self.group_count, 4), dtype=np.float64)
        self.group_name: list[str] = []
        self.group_highway: list[str] = []
        sample_xy: list[np.ndarray] = []
        sample_group: list[np.ndarray] = []

        for group, edges in enumerate(self.group_edges):
            first = edges[0]
            geom = self.edge_geoms[first]
            self.group_geometry.append(geom)
            self.group_bbox[group] = (
                float(geom[:, 0].min()),
                float(geom[:, 1].min()),
                float(geom[:, 0].max()),
                float(geom[:, 1].max()),
            )
            self.group_name.append(self.edge_name[first])
            self.group_highway.append(self.edge_highway[first])
            points = geom
            if len(geom) > 1:
                midpoints = (geom[:-1] + geom[1:]) * 0.5
                points = np.vstack((geom, midpoints))
            sample_xy.append(points)
            sample_group.append(np.full(len(points), group, dtype=np.int32))

        samples = np.vstack(sample_xy) if sample_xy else np.empty((0, 2))
        groups = np.concatenate(sample_group) if sample_group else np.empty(0, dtype=np.int32)
        self.road_tree = cKDTree(samples)
        self.road_sample_group = groups
        self.node_tree = cKDTree(self.node_xy)
        self.max_speed_mps = max(55.0, float(np.max(self.edge_length / self.edge_time)))
        self.bounds = (
            float(self.node_xy[:, 0].min()),
            float(self.node_xy[:, 1].min()),
            float(self.node_xy[:, 0].max()),
            float(self.node_xy[:, 1].max()),
        )

    def _graphml_arrays(self, source: Path) -> dict:
        """Convert the original bundled Rio GraphML into compact runtime arrays."""
        import osmnx as ox

        graph = ox.project_graph(ox.load_graphml(source))
        node_ids = list(graph.nodes)
        node_id_to_idx = {node_id: idx for idx, node_id in enumerate(node_ids)}
        raw_xy = np.asarray(
            [[float(graph.nodes[node]["x"]), float(graph.nodes[node]["y"])] for node in node_ids],
            dtype=np.float64,
        )
        origin = (raw_xy.min(axis=0) + raw_xy.max(axis=0)) * 0.5
        node_xy = ((raw_xy - origin) / 1000.0).astype(np.float32)

        edge_u: list[int] = []
        edge_v: list[int] = []
        edge_length: list[float] = []
        edge_time: list[float] = []
        edge_speed: list[float] = []
        edge_highway: list[str] = []
        edge_name: list[str] = []
        edge_group: list[int] = []
        geom_coords: list[tuple[float, float]] = []
        geom_offsets = [0]
        group_lookup: dict[tuple[int, int], int] = {}
        fallback_speed = {
            "motorway": 90, "trunk": 70, "primary": 55, "secondary": 45,
            "tertiary": 38, "unclassified": 30, "residential": 28, "service": 18,
        }

        for u, v, _key, data in graph.edges(keys=True, data=True):
            u_idx, v_idx = node_id_to_idx[u], node_id_to_idx[v]
            length_m = max(0.1, float(data.get("length", 0.0)))
            travel_time = float(data.get("travel_time", 0.0) or 0.0)
            if not np.isfinite(travel_time) or travel_time <= 0:
                travel_time = length_m / (fallback_speed.get(str(data.get("highway", "")), 30) / 3.6)
            highway_raw = data.get("highway", "unclassified")
            highway = str(highway_raw[0] if isinstance(highway_raw, (list, tuple)) else highway_raw)
            name_raw = data.get("name", "")
            if isinstance(name_raw, (list, tuple)):
                name = " / ".join(str(item) for item in name_raw)
            else:
                name = "" if name_raw is None else str(name_raw)
            pair = (min(u_idx, v_idx), max(u_idx, v_idx))
            if pair not in group_lookup:
                group_lookup[pair] = len(group_lookup)
            geometry = data.get("geometry")
            if geometry is not None and hasattr(geometry, "coords"):
                coords = np.asarray(geometry.coords, dtype=np.float64)[:, :2]
            else:
                coords = np.asarray([raw_xy[u_idx], raw_xy[v_idx]], dtype=np.float64)
            coords = (coords - origin) / 1000.0
            edge_u.append(u_idx)
            edge_v.append(v_idx)
            edge_length.append(length_m)
            edge_time.append(travel_time)
            edge_speed.append(float(np.clip(length_m / travel_time, 0.5, 55.0)))
            edge_highway.append(highway)
            edge_name.append(name)
            edge_group.append(group_lookup[pair])
            geom_coords.extend((float(x), float(y)) for x, y in coords)
            geom_offsets.append(len(geom_coords))

        self.meta["nodes"] = len(node_ids)
        self.meta["edges"] = len(edge_u)
        self.meta["road_segments"] = len(group_lookup)
        self.meta["actual_extent_km"] = [
            round(float(np.ptp(node_xy[:, 0])), 2),
            round(float(np.ptp(node_xy[:, 1])), 2),
        ]
        self.meta["bounds_km"] = [
            float(node_xy[:, 0].min()), float(node_xy[:, 1].min()),
            float(node_xy[:, 0].max()), float(node_xy[:, 1].max()),
        ]
        return {
            "node_xy": node_xy,
            "edge_u": np.asarray(edge_u, dtype=np.int32),
            "edge_v": np.asarray(edge_v, dtype=np.int32),
            "edge_length": np.asarray(edge_length, dtype=np.float32),
            "edge_time": np.asarray(edge_time, dtype=np.float32),
            "edge_speed": np.asarray(edge_speed, dtype=np.float32),
            "edge_group": np.asarray(edge_group, dtype=np.int32),
            "geom_xy": np.asarray(geom_coords, dtype=np.float32).reshape((-1, 2)),
            "geom_offsets": np.asarray(geom_offsets, dtype=np.int32),
            "edge_highway": np.asarray(edge_highway),
            "edge_name": np.asarray(edge_name),
        }

    def nearest_node(self, point: tuple[float, float]) -> int:
        _, index = self.node_tree.query(point)
        return int(index)

    def nearest_road(self, point: tuple[float, float], radius_km: float) -> int | None:
        distance, index = self.road_tree.query(point)
        if not np.isfinite(distance) or distance > radius_km:
            return None
        return int(self.road_sample_group[int(index)])

    def groups_in_rect(self, x1: float, y1: float, x2: float, y2: float) -> set[int]:
        left, right = sorted((x1, x2))
        bottom, top = sorted((y1, y2))
        overlaps = (
            (self.group_bbox[:, 2] >= left)
            & (self.group_bbox[:, 0] <= right)
            & (self.group_bbox[:, 3] >= bottom)
            & (self.group_bbox[:, 1] <= top)
        )
        candidates = np.flatnonzero(overlaps)
        if len(candidates) == 0:
            return set()
        region_box = box(left, bottom, right, top)
        affected: set[int] = set()
        for raw_group in candidates:
            group = int(raw_group)
            min_x, min_y, max_x, max_y = self.group_bbox[group]
            if min_x >= left and max_x <= right and min_y >= bottom and max_y <= top:
                affected.add(group)
            elif LineString(self.group_geometry[group]).intersects(region_box):
                affected.add(group)
        return affected


class Scenario:
    """Mutable traffic and global weather state for one map."""

    def __init__(self, data: MapData):
        self.data = data
        self.road_overrides: dict[int, str] = {}
        # Regions are ordered oldest-to-newest.  A newer region overrides an
        # older one where they overlap; a direct road edit overrides both.
        self.regions: list[dict] = []
        self.next_region_id = 1
        self.undo_stack: list[dict] = []
        self.revision = 0
        self._cache: dict[int, str] = {}
        self.weather = "clear"
        self.source: int | None = None
        self.target: int | None = None
        self.route_edges: list[int] = []
        self.route_nodes: list[int] = []
        self.expansion_order: list[int] = []
        self.route_length_m = 0.0
        self.route_time_s = 0.0
        self.route_runtime_ms = 0.0
        self.route_valid = False

    def effective_state(self, group: int) -> str:
        direct = self.road_overrides.get(group)
        if direct is not None:
            return direct
        cached = self._cache.get(group)
        if cached is not None:
            return cached
        state = "normal"
        for region in reversed(self.regions):
            if group in region["impacted"]:
                state = region["state"]
                break
        self._cache[group] = state
        return state

    def edge_weight(self, edge_id: int) -> float | None:
        rule = TRAFFIC_STATES[self.effective_state(int(self.data.edge_group[edge_id]))]
        if rule.blocked:
            return None
        weight = float(self.data.edge_time[edge_id]) * rule.multiplier + rule.delay_s
        if self.weather != "clear":
            weather = WEATHER_STATES[self.weather]
            if self.data.edge_highway[edge_id] in WEATHER_MAJOR_HIGHWAYS:
                weight *= weather.major_multiplier
            else:
                weight *= weather.default_multiplier
        return weight

    def snapshot(self) -> dict:
        return {
            "road_overrides": copy.deepcopy(self.road_overrides),
            "regions": copy.deepcopy(self.regions),
            "next_region_id": self.next_region_id,
            "weather": self.weather,
            "source": self.source,
            "target": self.target,
            "route_edges": list(self.route_edges),
            "route_nodes": list(self.route_nodes),
            "expansion_order": list(self.expansion_order),
            "route_length_m": self.route_length_m,
            "route_time_s": self.route_time_s,
            "route_runtime_ms": self.route_runtime_ms,
            "route_valid": self.route_valid,
        }

    def restore(self, snap: dict) -> None:
        self.road_overrides = copy.deepcopy(snap["road_overrides"])
        self.regions = copy.deepcopy(snap["regions"])
        self.next_region_id = snap["next_region_id"]
        self.weather = snap.get("weather", "clear")
        self.source = snap["source"]
        self.target = snap["target"]
        self.route_edges = list(snap["route_edges"])
        self.route_nodes = list(snap["route_nodes"])
        self.expansion_order = list(snap["expansion_order"])
        self.route_length_m = snap["route_length_m"]
        self.route_time_s = snap["route_time_s"]
        self.route_runtime_ms = snap["route_runtime_ms"]
        self.route_valid = snap["route_valid"]
        self._state_changed()

    def checkpoint(self) -> None:
        self.undo_stack.append(self.snapshot())

    def undo(self) -> bool:
        if not self.undo_stack:
            return False
        self.restore(self.undo_stack.pop())
        return True

    def _state_changed(self) -> None:
        self.revision += 1
        self._cache.clear()

    def set_road(self, group: int, state: str) -> None:
        if state not in TRAFFIC_STATES:
            raise ValueError(f"Unknown traffic state: {state}")
        self.road_overrides[int(group)] = state
        self._state_changed()

    def set_weather(self, weather: str) -> None:
        if weather not in WEATHER_STATES:
            raise ValueError(f"Unknown weather state: {weather}")
        self.weather = weather
        self._state_changed()

    def add_region(self, rect: tuple[float, float, float, float], state: str) -> dict:
        if state not in TRAFFIC_STATES:
            raise ValueError(f"Unknown traffic state: {state}")
        x1, y1, x2, y2 = rect
        left, right = sorted((x1, x2))
        bottom, top = sorted((y1, y2))
        impacted = self.data.groups_in_rect(left, bottom, right, top)
        region = {
            "id": self.next_region_id,
            "rect": (left, bottom, right, top),
            "state": state,
            "impacted": impacted,
        }
        self.next_region_id += 1
        self.regions.append(region)
        self._state_changed()
        return region

    def clear_all(self) -> None:
        self.road_overrides.clear()
        self.regions.clear()
        self.weather = "clear"
        self._state_changed()

    def route_edge_weights(self) -> list[float | None]:
        return [self.edge_weight(edge_id) for edge_id in self.route_edges]

    def explicit_groups(self) -> set[int]:
        groups = set(self.road_overrides)
        for region in self.regions:
            groups.update(region["impacted"])
        return groups


def astar(data: MapData, scenario: Scenario, source: int, target: int) -> dict:
    """Run A* with traffic- and weather-adjusted edge costs.

    Congestion, accidents and weather only increase cost, while closures only
    remove edges, so the free-flow Euclidean heuristic stays admissible.
    """
    started = time.perf_counter()
    target_x, target_y = data.node_xy[target]
    speed = data.max_speed_mps

    def heuristic(node: int) -> float:
        dx = float(data.node_xy[node, 0] - target_x)
        dy = float(data.node_xy[node, 1] - target_y)
        return math.hypot(dx, dy) * 1000.0 / speed

    counter = 0
    queue = [(heuristic(source), counter, source)]
    g_score = {source: 0.0}
    parent_edge: dict[int, int] = {}
    closed: set[int] = set()
    expansion_order: list[int] = []

    while queue:
        _, _, current = heapq.heappop(queue)
        if current in closed:
            continue
        closed.add(current)
        expansion_order.append(current)
        if current == target:
            break
        current_score = g_score[current]
        for edge_id in data.out_edges[current]:
            weight = scenario.edge_weight(edge_id)
            if weight is None:
                continue
            neighbor = int(data.edge_v[edge_id])
            candidate = current_score + weight
            if candidate < g_score.get(neighbor, math.inf):
                g_score[neighbor] = candidate
                parent_edge[neighbor] = edge_id
                counter += 1
                heapq.heappush(queue, (candidate + heuristic(neighbor), counter, neighbor))

    if target not in g_score:
        raise NoRouteError("无法到达终点")

    route_edges: list[int] = []
    route_nodes = [target]
    node = target
    while node != source:
        edge_id = parent_edge[node]
        route_edges.append(edge_id)
        node = int(data.edge_u[edge_id])
        route_nodes.append(node)
    route_edges.reverse()
    route_nodes.reverse()

    runtime_ms = (time.perf_counter() - started) * 1000.0
    length_m = float(sum(data.edge_length[edge] for edge in route_edges))
    time_s = float(sum(scenario.edge_weight(edge) or 0.0 for edge in route_edges))
    return {
        "route_edges": route_edges,
        "route_nodes": route_nodes,
        "expansion_order": expansion_order,
        "length_m": length_m,
        "time_s": time_s,
        "runtime_ms": runtime_ms,
    }


def route_diff(
    data: MapData,
    old_route: Iterable[int],
    new_route: Iterable[int],
) -> int:
    """Count directed edges removed from the previous route."""
    old_set = set(old_route)
    new_set = set(new_route)
    return len(old_set - new_set)
