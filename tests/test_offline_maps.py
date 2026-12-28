from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from traffic_core import MapData, NoRouteError, Scenario, astar  # noqa: E402


class OfflineMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((ROOT / "maps" / "manifest.json").read_text(encoding="utf-8"))
        cls.loaded: dict[str, MapData] = {}
        cls.timings: dict[str, float] = {}
        for map_id, metadata in cls.manifest.items():
            started = time.perf_counter()
            cls.loaded[map_id] = MapData(ROOT / "maps", metadata)
            cls.timings[map_id] = time.perf_counter() - started

    def sample_nodes(self, data: MapData) -> tuple[int, int]:
        source = data.nearest_node((0.0, 0.0))
        distances = np.hypot(
            data.node_xy[:, 0] - data.node_xy[source, 0],
            data.node_xy[:, 1] - data.node_xy[source, 1],
        )
        span = min(np.ptp(data.node_xy[:, 0]), np.ptp(data.node_xy[:, 1]))
        target = int(np.argmin(np.abs(distances - span * 0.32)))
        return source, target

    def test_three_maps_have_expected_scale_and_detail(self):
        self.assertEqual(list(self.loaded), ["heu_harbin", "shanghai", "paris", "rio"])
        expected = {
            "heu_harbin": (74.5, 75.5),
            "shanghai": (49.5, 50.5),
            "paris": (30.0, 32.5),
            "rio": (6.2, 7.7),
        }
        for map_id, data in self.loaded.items():
            low, high = expected[map_id]
            width, height = data.meta["actual_extent_km"]
            self.assertGreaterEqual(width, low, map_id)
            self.assertLessEqual(width, high, map_id)
            self.assertGreaterEqual(height, low, map_id)
            self.assertLessEqual(height, high, map_id)
            self.assertGreater(data.meta["road_segments"], 2000 if map_id == "rio" else 15000, map_id)
            self.assertTrue(np.isfinite(data.node_xy).all(), map_id)
            self.assertTrue((data.edge_time > 0).all(), map_id)

    def test_every_map_routes_with_free_flow_time(self):
        for map_id, data in self.loaded.items():
            with self.subTest(map_id=map_id):
                scenario = Scenario(data)
                source, target = self.sample_nodes(data)
                result = astar(data, scenario, source, target)
                self.assertTrue(result["route_edges"])
                self.assertEqual(result["route_nodes"][0], source)
                self.assertEqual(result["route_nodes"][-1], target)
                self.assertGreater(result["length_m"], 1000.0)
                self.assertGreater(result["time_s"], 0.0)
                self.assertLess(result["runtime_ms"], 20000.0)

    def test_traffic_penalty_changes_cost_and_can_reroute(self):
        for map_id, data in self.loaded.items():
            with self.subTest(map_id=map_id):
                scenario = Scenario(data)
                source, target = self.sample_nodes(data)
                baseline = astar(data, scenario, source, target)
                edge = baseline["route_edges"][len(baseline["route_edges"]) // 2]
                group = int(data.edge_group[edge])
                scenario.set_road(group, "congested")
                changed = astar(data, scenario, source, target)
                self.assertGreater(changed["time_s"], baseline["time_s"])
                if baseline["route_edges"] == changed["route_edges"]:
                    self.assertEqual(
                        scenario.edge_weight(edge),
                        data.edge_time[edge] * 2.8,
                    )

    def test_direct_override_region_and_normal_restore(self):
        data = self.loaded["heu_harbin"]
        scenario = Scenario(data)
        source, target = self.sample_nodes(data)
        baseline = astar(data, scenario, source, target)
        edge = baseline["route_edges"][len(baseline["route_edges"]) // 2]
        group = int(data.edge_group[edge])
        x, y = data.group_geometry[group].mean(axis=0)
        region = scenario.add_region((x - 0.5, y - 0.5, x + 0.5, y + 0.5), "closed")
        self.assertIn(group, region["impacted"])
        self.assertIsNone(scenario.edge_weight(edge))

        scenario.set_road(group, "normal")
        self.assertEqual(scenario.edge_weight(edge), data.edge_time[edge])
        scenario.set_road(group, "accident")
        self.assertAlmostEqual(scenario.edge_weight(edge), data.edge_time[edge] * 2.0 + 480.0, places=4)
        scenario.set_road(group, "normal")
        scenario.regions.clear()
        scenario._state_changed()
        restored = astar(data, scenario, source, target)
        self.assertAlmostEqual(restored["time_s"], baseline["time_s"], places=3)

    def test_closed_network_reports_unreachable(self):
        data = self.loaded["shanghai"]
        scenario = Scenario(data)
        source = data.nearest_node((0.0, 0.0))
        groups = {int(data.edge_group[edge]) for edge in data.out_edges[source]}
        for group in groups:
            scenario.set_road(group, "closed")
        with self.assertRaises(NoRouteError):
            astar(data, scenario, source, int(np.argmax(data.node_xy[:, 0])))

    def test_undo_restores_previous_scenario(self):
        data = self.loaded["paris"]
        scenario = Scenario(data)
        source, target = self.sample_nodes(data)
        result = astar(data, scenario, source, target)
        scenario.route_edges = result["route_edges"]
        scenario.route_valid = True
        scenario.checkpoint()
        group = int(data.edge_group[result["route_edges"][0]])
        original_weight = scenario.edge_weight(result["route_edges"][0])
        scenario.set_road(group, "closed")
        self.assertNotEqual(scenario.edge_weight(result["route_edges"][0]), original_weight)
        self.assertTrue(scenario.undo())
        self.assertEqual(scenario.edge_weight(result["route_edges"][0]), original_weight)
        self.assertEqual(scenario.route_edges, result["route_edges"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
