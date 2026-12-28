from __future__ import annotations

import sys
import tkinter as tk
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multi_map_demo import MultiMapDemo  # noqa: E402
from traffic_core import TRAFFIC_STATES  # noqa: E402


class UiSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tk.Tk()
        cls.root.withdraw()
        cls.app = MultiMapDemo(cls.root)
        cls.root.update_idletasks()

    @classmethod
    def tearDownClass(cls):
        cls.root.destroy()

    def test_initial_map_is_heu_and_has_route(self):
        self.assertEqual(self.app.map_ids[0], "heu_harbin")
        self.app.load_map("heu_harbin", autoroute=True)
        self.assertEqual(self.app.data.id, "heu_harbin")
        self.assertTrue(self.app.session.route_valid)
        self.assertGreater(len(self.app.session.route_edges), 5)
        self.assertIn("分钟", self.app.status_var.get())

    def test_all_three_maps_load_and_autoroute(self):
        for index, map_id in enumerate(self.app.map_ids):
            with self.subTest(map_id=map_id):
                self.app.map_combo.current(index)
                self.app.load_map(map_id, autoroute=True)
                self.root.update_idletasks()
                self.assertEqual(self.app.data.id, map_id)
                self.assertTrue(self.app.session.route_valid)
                self.assertGreater(len(self.app.session.route_edges), 5)

    def test_road_edit_replans_and_undo_restores(self):
        self.app.load_map("shanghai", autoroute=True)
        route = list(self.app.session.route_edges)
        old_time = self.app.session.route_time_s
        edge = route[len(route) // 2]
        group = int(self.app.data.edge_group[edge])
        self.app.state_var.set("congested")
        self.app.apply_road_state(group)
        self.assertEqual(self.app.session.effective_state(group), "congested")
        self.assertTrue(self.app.session.route_valid)
        self.assertGreater(self.app.session.route_time_s, old_time)
        self.assertIn("已", self.app.status_var.get())
        self.app.undo()
        self.assertEqual(self.app.session.route_edges, route)
        self.assertNotIn(group, self.app.session.road_overrides)

    def test_region_edit_marks_multiple_roads_and_undo_restores(self):
        self.app.load_map("paris", autoroute=True)
        route = list(self.app.session.route_edges)
        edge = route[len(route) // 2]
        group = int(self.app.data.edge_group[edge])
        x, y = self.app.data.group_geometry[group].mean(axis=0)
        impacted = self.app.data.groups_in_rect(x - 0.35, y - 0.35, x + 0.35, y + 0.35)
        self.assertGreater(len(impacted), 1)
        self.app.state_var.set("accident")
        self.app.apply_region((x - 0.35, y - 0.35), (x + 0.35, y + 0.35))
        self.assertEqual(len(self.app.session.regions), 1)
        self.assertEqual(self.app.session.effective_state(group), "accident")
        self.assertTrue(self.app.session.route_valid)
        self.assertIn("事故", self.app.status_var.get())
        self.app.undo()
        self.assertEqual(self.app.session.regions, [])
        self.assertEqual(self.app.session.route_edges, route)

    def test_normal_state_restores_edge_weight(self):
        self.app.load_map("heu_harbin", autoroute=True)
        data = self.app.data
        group = int(data.edge_group[self.app.session.route_edges[0]])
        edge = self.app.session.route_edges[0]
        baseline = data.edge_time[edge]
        self.app.state_var.set("closed")
        self.app.apply_road_state(group)
        self.assertNotEqual(self.app.session.edge_weight(edge), baseline)
        self.app.state_var.set("normal")
        self.app.apply_road_state(group)
        self.assertAlmostEqual(self.app.session.edge_weight(edge), baseline, places=4)
        self.assertEqual(TRAFFIC_STATES["normal"].multiplier, 1.0)

    def test_mouse_road_and_region_tools_apply_state(self):
        self.root.deiconify()
        self.root.geometry("1200x760")
        self.root.update()
        self.app.load_map("shanghai", autoroute=True)
        self.root.update()
        edge = self.app.session.route_edges[len(self.app.session.route_edges) // 2]
        group = int(self.app.data.edge_group[edge])
        x, y = self.app.data.group_geometry[group][len(self.app.data.group_geometry[group]) // 2]
        pixel_x, pixel_y = self.app.ax.transData.transform((x, y))
        event = SimpleNamespace(
            inaxes=self.app.ax,
            xdata=x,
            ydata=y,
            x=float(pixel_x),
            y=float(pixel_y),
            button=1,
        )
        self.app.state_var.set("closed")
        self.app.set_tool("road")
        self.app.on_press(event)
        self.assertEqual(self.app.session.effective_state(group), "closed")
        self.assertTrue(self.app.session.route_valid)

        self.app.undo()
        self.app.state_var.set("congested")
        self.app.set_tool("region")
        for x0, y0 in ((x - 0.2, y - 0.2), (x + 0.2, y + 0.2)):
            px, py = self.app.ax.transData.transform((x0, y0))
            self.app.on_press(
                SimpleNamespace(
                    inaxes=self.app.ax,
                    xdata=x0,
                    ydata=y0,
                    x=float(px),
                    y=float(py),
                    button=1,
                )
            )
        self.assertEqual(len(self.app.session.regions), 1)
        self.assertEqual(self.app.session.effective_state(group), "congested")
        self.root.withdraw()


if __name__ == "__main__":
    unittest.main(verbosity=2)
