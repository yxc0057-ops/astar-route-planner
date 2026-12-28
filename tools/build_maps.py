"""Build the bundled, offline road maps used by the interactive demo.

This authoring tool is not needed to run the demo.  It reads cached public
OpenStreetMap extracts, crops them to fixed squares and writes compressed,
pre-projected snapshots to ``maps/<id>.pkl.gz``.

The three source extracts used for this build are public downloads:
  - Heilongjiang: https://download.openstreetmap.fr/extracts/asia/china/
  - Shanghai:     https://download.openstreetmap.fr/extracts/asia/china/
  - Paris + 3 neighbouring departments:
                  https://download.openstreetmap.fr/extracts/europe/france/ile_de_france/
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
from pathlib import Path

import networkx as nx
import numpy as np
from pyproj import Geod, Transformer
from pyrosm import OSM


HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE.parent
MAP_DIR = OUTPUT_DIR / "maps"
CACHE_DIR = OUTPUT_DIR.parent.parent / "work" / "map_cache"

MAP_SPECS = {
    "heu_harbin": {
        "name": "哈尔滨工程大学 · 哈尔滨",
        "short_name": "哈尔滨工程大学",
        "subtitle": "以哈尔滨工程大学为中心的 75 km × 75 km 路网",
        "center": (45.7748897, 126.6764826),
        "size_km": (75.0, 75.0),
        "utm_zone": 52,
        "files": ["heilongjiang-latest.osm.pbf"],
        "network": "driving+service",
        "marker": {"name": "哈尔滨工程大学", "lat": 45.7748897, "lon": 126.6764826},
    },
    "shanghai": {
        "name": "上海 · 中心城区与浦东",
        "short_name": "上海",
        "subtitle": "约 50 km × 50 km，覆盖浦西中心城区、浦东及近郊",
        "center": (31.2304, 121.4737),
        "size_km": (50.0, 50.0),
        "utm_zone": 51,
        "files": ["shanghai-latest.osm.pbf"],
        "network": "driving",
        "marker": {"name": "人民广场", "lat": 31.2304, "lon": 121.4737},
    },
    "paris": {
        "name": "巴黎 · 市区与近郊",
        "short_name": "巴黎",
        "subtitle": "约 32 km × 32 km，由巴黎及周边三省路网拼接",
        "center": (48.8566, 2.3522),
        "size_km": (32.0, 32.0),
        "utm_zone": 31,
        "files": [
            "paris.osm.pbf",
            "hauts_de_seine.osm.pbf",
            "seine_saint_denis.osm.pbf",
            "val_de_marne.osm.pbf",
        ],
        "network": "driving",
        "marker": {"name": "巴黎中心", "lat": 48.8566, "lon": 2.3522},
    },
}

# Free-flow estimates used only when an OSM way has no truthful numeric
# maxspeed.  They provide consistent travel-time costs for the demo.
HIGHWAY_SPEED_KPH = {
    "motorway": 90,
    "motorway_link": 55,
    "trunk": 70,
    "trunk_link": 50,
    "primary": 55,
    "primary_link": 42,
    "secondary": 45,
    "secondary_link": 36,
    "tertiary": 38,
    "tertiary_link": 30,
    "unclassified": 30,
    "residential": 28,
    "living_street": 18,
    "service": 18,
}


def square_bbox(center: tuple[float, float], size_km: tuple[float, float]) -> tuple[float, float, float, float]:
    """Return west, south, east, north for geodesic square extents."""
    lat, lon = center
    east_km, north_km = size_km
    geod = Geod(ellps="WGS84")
    west, _, _ = geod.fwd(lon, lat, 270, east_km * 500)
    east, _, _ = geod.fwd(lon, lat, 90, east_km * 500)
    _, south, _ = geod.fwd(lon, lat, 180, north_km * 500)
    _, north, _ = geod.fwd(lon, lat, 0, north_km * 500)
    return (round(west, 6), round(south, 6), round(east, 6), round(north, 6))


def normalize_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    if isinstance(value, (list, tuple)):
        return " / ".join(dict.fromkeys(str(item) for item in value if str(item)))
    return str(value)


def first_highway(value) -> str:
    if isinstance(value, (list, tuple)) and value:
        value = value[0]
    return str(value or "unclassified").split(";")[0]


def graph_from_extracts(map_id: str, spec: dict, bbox: tuple[float, float, float, float]) -> nx.MultiDiGraph:
    graphs: list[nx.MultiDiGraph] = []
    for filename in spec["files"]:
        path = CACHE_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing cached source extract: {path}")
        print(f"[{map_id}] reading {filename} inside bbox {bbox} ...", flush=True)
        osm = OSM(str(path), bounding_box=list(bbox), progress=None)
        graph = osm.get_graph(
            network_type=spec["network"],
            graph_type="networkx",
            simplify=True,
            retain_all=False,
            osmnx_compatible=True,
        )
        if graph is None or len(graph) == 0:
            raise RuntimeError(f"No road graph produced from {filename}")
        print(f"[{map_id}]   {len(graph):,} nodes, {len(graph.edges):,} edges", flush=True)
        graphs.append(graph)

    if len(graphs) == 1:
        return graphs[0]

    combined = nx.MultiDiGraph()
    for graph in graphs:
        for node, attrs in graph.nodes(data=True):
            combined.add_node(node, **attrs)
        for u, v, _key, attrs in graph.edges(keys=True, data=True):
            combined.add_edge(u, v, **attrs)
    return combined


def compact_graph(map_id: str, spec: dict, graph: nx.MultiDiGraph) -> tuple[dict, dict]:
    print(f"[{map_id}] keeping largest strongly connected component ...", flush=True)
    largest = max(nx.strongly_connected_components(graph), key=len)
    graph = graph.subgraph(largest).copy()
    print(f"[{map_id}]   {len(graph):,} nodes, {len(graph.edges):,} edges", flush=True)

    transformer = Transformer.from_crs(
        "EPSG:4326",
        f"EPSG:326{spec['utm_zone']}",
        always_xy=True,
    )
    center_x, center_y = transformer.transform(spec["center"][1], spec["center"][0])

    node_ids = list(graph.nodes)
    node_id_to_idx = {node_id: idx for idx, node_id in enumerate(node_ids)}
    node_xy = np.empty((len(node_ids), 2), dtype=np.float32)
    for idx, node_id in enumerate(node_ids):
        data = graph.nodes[node_id]
        x, y = transformer.transform(float(data["x"]), float(data["y"]))
        node_xy[idx, 0] = (x - center_x) / 1000.0
        node_xy[idx, 1] = (y - center_y) / 1000.0

    # Extract readers return complete ways crossing the requested box.  Trim
    # nodes to the exact square so the bundled map really has the advertised
    # 75 / 50 / 32 km extent.
    half_width = spec["size_km"][0] / 2.0
    half_height = spec["size_km"][1] / 2.0
    keep_nodes = [
        node_id
        for idx, node_id in enumerate(node_ids)
        if abs(float(node_xy[idx, 0])) <= half_width and abs(float(node_xy[idx, 1])) <= half_height
    ]
    graph = graph.subgraph(keep_nodes).copy()
    largest_inside = max(nx.strongly_connected_components(graph), key=len)
    graph = graph.subgraph(largest_inside).copy()
    node_ids = list(graph.nodes)
    node_id_to_idx = {node_id: idx for idx, node_id in enumerate(node_ids)}
    node_xy = np.empty((len(node_ids), 2), dtype=np.float32)
    for idx, node_id in enumerate(node_ids):
        data = graph.nodes[node_id]
        x, y = transformer.transform(float(data["x"]), float(data["y"]))
        node_xy[idx, 0] = (x - center_x) / 1000.0
        node_xy[idx, 1] = (y - center_y) / 1000.0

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

    for u, v, _key, data in graph.edges(keys=True, data=True):
        u_idx = node_id_to_idx[u]
        v_idx = node_id_to_idx[v]
        length_m = max(0.1, float(data.get("length", 0.0)))
        highway = first_highway(data.get("highway"))
        speed_kph = float(HIGHWAY_SPEED_KPH.get(highway, 30))
        travel_time = length_m / (speed_kph / 3.6)

        pair = (min(u_idx, v_idx), max(u_idx, v_idx))
        if pair not in group_lookup:
            group_lookup[pair] = len(group_lookup)

        geometry = data.get("geometry")
        if geometry is not None and hasattr(geometry, "coords"):
            coords = np.asarray(geometry.coords, dtype=np.float64)[:, :2]
        else:
            coords = np.asarray(
                [
                    [float(graph.nodes[u]["x"]), float(graph.nodes[u]["y"])],
                    [float(graph.nodes[v]["x"]), float(graph.nodes[v]["y"])],
                ],
                dtype=np.float64,
            )
        projected_x, projected_y = transformer.transform(coords[:, 0], coords[:, 1])
        projected = np.column_stack(
            ((np.asarray(projected_x) - center_x) / 1000.0, (np.asarray(projected_y) - center_y) / 1000.0)
        )
        if len(projected) < 2:
            projected = np.asarray([node_xy[u_idx], node_xy[v_idx]], dtype=np.float64)

        edge_u.append(u_idx)
        edge_v.append(v_idx)
        edge_length.append(length_m)
        edge_time.append(travel_time)
        edge_speed.append(speed_kph / 3.6)
        edge_highway.append(highway)
        edge_name.append(normalize_text(data.get("name")))
        edge_group.append(group_lookup[pair])
        geom_coords.extend((float(x), float(y)) for x, y in projected)
        geom_offsets.append(len(geom_coords))

    arrays = {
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

    xs = node_xy[:, 0]
    ys = node_xy[:, 1]
    bbox = square_bbox(spec["center"], spec["size_km"])
    metadata = {
        "id": map_id,
        "name": spec["name"],
        "short_name": spec["short_name"],
        "subtitle": spec["subtitle"],
        "bbox_wgs84": list(bbox),
        "requested_size_km": list(spec["size_km"]),
        "actual_extent_km": [round(float(np.ptp(xs)), 2), round(float(np.ptp(ys)), 2)],
        "center": list(spec["center"]),
        "marker": spec.get("marker"),
        "nodes": len(node_ids),
        "edges": len(edge_u),
        "road_segments": len(group_lookup),
        "source": "© OpenStreetMap contributors, ODbL",
        "source_url": "https://www.openstreetmap.org/copyright",
        "bounds_km": [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())],
    }
    print(
        f"[{map_id}] compact: {metadata['nodes']:,} nodes, {metadata['edges']:,} directed edges, "
        f"extent {metadata['actual_extent_km']} km",
        flush=True,
    )
    return arrays, metadata


def build(map_id: str) -> None:
    spec = MAP_SPECS[map_id]
    bbox = square_bbox(spec["center"], spec["size_km"])
    graph = graph_from_extracts(map_id, spec, bbox)
    arrays, metadata = compact_graph(map_id, spec, graph)
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    target = MAP_DIR / f"{map_id}.pkl.gz"
    with gzip.open(target, "wb", compresslevel=6) as stream:
        pickle.dump(arrays, stream, protocol=pickle.HIGHEST_PROTOCOL)
    metadata["file"] = target.name
    metadata["bytes"] = target.stat().st_size
    manifest_path = MAP_DIR / "manifest.json"
    manifest = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[map_id] = metadata
    order = ["heu_harbin", "shanghai", "paris"]
    ordered = {key: manifest[key] for key in order if key in manifest}
    for key, value in manifest.items():
        ordered.setdefault(key, value)
    manifest_path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{map_id}] wrote {target} ({target.stat().st_size / 1024 / 1024:.1f} MiB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", nargs="*", choices=list(MAP_SPECS))
    args = parser.parse_args()
    for map_id in args.maps or list(MAP_SPECS):
        build(map_id)


if __name__ == "__main__":
    main()
