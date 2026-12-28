"""Curated real-world landmarks inside the bundled offline maps.

Each landmark is snapped to a road-network node so it can be used both as a
map reference for choosing start/end points and as an ALT heuristic landmark.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from traffic_core import MapData


@dataclass(frozen=True)
class MapLandmark:
    name: str
    lat: float
    lon: float
    node: int
    x: float
    y: float
    snap_m: int
    offset_x: float
    offset_y: float
    align: str


# Projection origins are those used when the bundled maps were generated:
# local x/y in km are (EPSG projected metres - origin) / 1000.
PROJECTIONS: dict[str, dict] = {
    "heu_harbin": {"epsg": 32652, "origin": (319357.729919, 5071662.18033)},
    "shanghai": {"epsg": 32651, "origin": (354633.648993, 3456140.529642)},
    "paris": {"epsg": 32631, "origin": (452482.532703, 5411717.176869)},
    "rio": {"epsg": 32723, "origin": (685559.660258, 7463533.306143)},
}


# ``node`` and ``xy`` are the pre-snapped bundled-map node.  They are checked
# against the loaded map at runtime; if a map was regenerated, coordinates are
# re-projected from lat/lon and snapped through the map's KD-tree.
LANDMARK_DEFINITIONS: dict[str, tuple[dict, ...]] = {
    "heu_harbin": (
        {
            "name": "索菲亚教堂", "lat": 45.7681, "lon": 126.6215,
            "node": 1531, "xy": (-4.20642, -0.6337), "snap_m": 91,
            "offset": (-9, -8), "align": "right",
        },
        {
            "name": "哈尔滨工程大学", "lat": 45.7748897, "lon": 126.6764826,
            "node": 27348, "xy": (0.02937, 0.01208), "snap_m": 32,
            "offset": (9, 8), "align": "left",
        },
        {
            "name": "哈尔滨工业大学", "lat": 45.7428, "lon": 126.6324,
            "node": 8076, "xy": (-3.47232, -3.39541), "snap_m": 92,
            "offset": (-9, -9), "align": "right",
        },
        {
            "name": "太阳岛", "lat": 45.79, "lon": 126.595,
            "node": 8537, "xy": (-6.39003, 1.99369), "snap_m": 166,
            "offset": (-9, -8), "align": "right",
        },
        {
            "name": "冰雪大世界", "lat": 45.8125, "lon": 126.5786,
            "node": 15460, "xy": (-7.47822, 4.58091), "snap_m": 177,
            "offset": (-9, 8), "align": "right",
        },
    ),
    "shanghai": (
        {
            "name": "人民广场", "lat": 31.2304, "lon": 121.4737,
            "node": 3743, "xy": (0.01797, 0.00456), "snap_m": 19,
            "offset": (-8, 9), "align": "right",
        },
        {
            "name": "外滩", "lat": 31.24, "lon": 121.4903,
            "node": 3102, "xy": (1.7006, 0.98083), "snap_m": 122,
            "offset": (0, 11), "align": "center",
        },
        {
            "name": "东方明珠", "lat": 31.2397, "lon": 121.4998,
            "node": 12722, "xy": (2.50367, 0.99417), "snap_m": 4,
            "offset": (9, 2), "align": "left",
        },
        {
            "name": "豫园", "lat": 31.2272, "lon": 121.4921,
            "node": 2496, "xy": (1.80609, -0.40371), "snap_m": 63,
            "offset": (8, -9), "align": "left",
        },
        {
            "name": "静安寺", "lat": 31.2232, "lon": 121.4454,
            "node": 1024, "xy": (-2.73577, -0.72514), "snap_m": 46,
            "offset": (-9, 7), "align": "right",
        },
    ),
    "paris": (
        {
            "name": "埃菲尔铁塔", "lat": 48.8584, "lon": 2.2945,
            "node": 11398, "xy": (-4.2927, 0.05643), "snap_m": 192,
            "offset": (-9, -7), "align": "right",
        },
        {
            "name": "卢浮宫", "lat": 48.8606, "lon": 2.3376,
            "node": 1191, "xy": (-0.95266, 0.55588), "snap_m": 153,
            "offset": (-8, 9), "align": "right",
        },
        {
            "name": "巴黎圣母院", "lat": 48.853, "lon": 2.3499,
            "node": 8675, "xy": (-0.22234, -0.32793), "snap_m": 87,
            "offset": (8, -9), "align": "left",
        },
        {
            "name": "凯旋门", "lat": 48.8738, "lon": 2.295,
            "node": 10209, "xy": (-4.2366, 1.97723), "snap_m": 65,
            "offset": (-9, 8), "align": "right",
        },
        {
            "name": "蒙马特圣心堂", "lat": 48.8867, "lon": 2.3431,
            "node": 3204, "xy": (-0.49305, 3.32725), "snap_m": 148,
            "offset": (8, 6), "align": "left",
        },
    ),
    "rio": (
        {
            "name": "拉帕拱门", "lat": -22.9133, "lon": -43.1804,
            "node": 686, "xy": (1.03791, 1.39242), "snap_m": 19,
            "offset": (-9, 8), "align": "right",
        },
        {
            "name": "弗拉门戈公园", "lat": -22.93, "lon": -43.173,
            "node": 640, "xy": (1.67892, -0.49104), "snap_m": 116,
            "offset": (9, -7), "align": "left",
        },
        {
            "name": "糖面包山（乌尔卡）", "lat": -22.9471, "lon": -43.1657,
            "node": 520, "xy": (2.68218, -2.49227), "snap_m": 204,
            "offset": (-9, -4), "align": "right",
        },
        {
            "name": "里约艺术博物馆", "lat": -22.9094, "lon": -43.1757,
            "node": 757, "xy": (1.59704, 1.85513), "snap_m": 66,
            "offset": (9, 6), "align": "left",
        },
        {
            "name": "明日博物馆", "lat": -22.8947, "lon": -43.1794,
            "node": 2343, "xy": (1.05151, 3.17376), "snap_m": 306,
            "offset": (-9, 6), "align": "right",
        },
    ),
}


def _project_to_local(map_id: str, lat: float, lon: float) -> tuple[float, float]:
    projection = PROJECTIONS[map_id]
    try:
        from pyproj import Transformer
    except ImportError as exc:  # pragma: no cover - dependency is bundled in requirements
        raise RuntimeError("需要 pyproj 才能重新吸附地标；请使用随 demo 打包的地图或安装依赖") from exc
    transformer = Transformer.from_crs(
        "EPSG:4326", f"EPSG:{projection['epsg']}", always_xy=True
    )
    x, y = transformer.transform(float(lon), float(lat))
    origin_x, origin_y = projection["origin"]
    return (float(x - origin_x) / 1000.0, float(y - origin_y) / 1000.0)


def get_map_landmarks(data: MapData) -> list[MapLandmark]:
    """Return snapped curated landmarks for a bundled map (empty if unknown)."""
    map_id = str(getattr(data, "id", ""))
    definitions = LANDMARK_DEFINITIONS.get(map_id)
    if not definitions:
        return []
    landmarks: list[MapLandmark] = []
    for item in definitions:
        node = int(item["node"])
        stored_x, stored_y = item["xy"]
        valid = 0 <= node < data.node_count
        if valid:
            actual = data.node_xy[node]
            valid = float(np.hypot(actual[0] - stored_x, actual[1] - stored_y)) < 0.02
        if valid:
            x, y = float(data.node_xy[node, 0]), float(data.node_xy[node, 1])
            snap_m = int(item["snap_m"])
        else:
            local = _project_to_local(map_id, float(item["lat"]), float(item["lon"]))
            node = data.nearest_node(local)
            x, y = float(data.node_xy[node, 0]), float(data.node_xy[node, 1])
            snap_m = int(round(float(np.hypot(x - local[0], y - local[1])) * 1000.0))
        offset_x, offset_y = item["offset"]
        landmarks.append(
            MapLandmark(
                name=str(item["name"]),
                lat=float(item["lat"]),
                lon=float(item["lon"]),
                node=int(node),
                x=x,
                y=y,
                snap_m=int(snap_m),
                offset_x=float(offset_x),
                offset_y=float(offset_y),
                align=str(item["align"]),
            )
        )
    return landmarks


def curated_landmark_nodes(data: MapData) -> tuple[int, ...]:
    return tuple(landmark.node for landmark in get_map_landmarks(data))

