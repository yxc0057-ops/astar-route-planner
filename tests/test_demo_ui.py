from __future__ import annotations

import sys
import time
import tkinter as tk
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multi_map_demo import (  # noqa: E402
    ACCENT,
    CLOSED_TABLE_LIMIT,
    OPEN_TABLE_LIMIT,
    PLAYBACK_SPEEDS,
    MultiMapDemo,
)
from search_lab import get_landmark_index, search as search_lab  # noqa: E402
from traffic_core import Scenario  # noqa: E402


def artist_gids(artists) -> list[str]:
    return [
        artist.get_gid()
        for artist in artists
        if artist.get_visible() and artist.get_gid()
    ]


class DemoUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tk.Tk()
        cls.root.withdraw()
        cls.app = MultiMapDemo(cls.root)
        cls.app.load_map("rio", autoroute=True)
        cls.app.speed_var.set("8×")
        cls.root.update_idletasks()

    @classmethod
    def tearDownClass(cls):
        cls.app._stop_playing()
        cls.root.destroy()

    def setUp(self):
        app = self.app
        app._stop_playing()
        app.root.config(cursor="")
        if app.data is None or app.data.id != "rio":
            app.load_map("rio", autoroute=True)
        app.session = Scenario(app.data)
        app._sync_weather_ui()
        app.selected_group = None
        app.pending_region_corner = None
        app.interaction_var.set("pan")
        app.state_var.set("congested")
        app.heuristic_var.set("base")
        app.speed_var.set("8×")
        app.choose_example()
        app.update_tool_buttons()
        self.root.update_idletasks()

    def tearDown(self):
        self.app._stop_playing()
        self.root.update_idletasks()

    def wait_until(self, predicate, timeout: float = 2.5) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.root.update()
            if predicate():
                return True
            time.sleep(0.015)
        self.root.update()
        return bool(predicate())

    def start_playing(self) -> int:
        app = self.app
        app.set_heuristic("alt")
        app.run_demo()
        self.assertIsNotNone(app.demo_replay)
        app.demo_play()
        self.assertTrue(app._playing)
        self.assertIsNotNone(app._play_after_id)
        return app._play_generation

    def test_controls_exist_and_single_step_rewind_hides_and_shows_final_path(self):
        app = self.app
        self.assertEqual(
            [button.cget("text") for button in (
                app.prev_button, app.next_button, app.play_button, app.pause_button
            )],
            ["上一步", "下一步", "连续", "暂停"],
        )
        self.assertEqual(
            [app.heuristic_buttons[key].cget("text") for key in ("base", "alt")],
            ["基础启发", "ALT 启发"],
        )
        self.assertEqual(tuple(app.speed_combo.cget("values")), tuple(PLAYBACK_SPEEDS))
        traffic_legend = app.legend_canvas.find_withtag("legend-traffic")
        search_legend = app.legend_canvas.find_withtag("legend-search")
        landmark_legend = app.legend_canvas.find_withtag("legend-landmark")
        self.assertTrue(traffic_legend)
        self.assertTrue(search_legend)
        self.assertTrue(landmark_legend)
        self.assertTrue(set(traffic_legend).isdisjoint(search_legend))
        self.assertTrue(set(landmark_legend).isdisjoint(search_legend))
        search_words = "".join(
            app.legend_canvas.itemcget(item, "text")
            for item in search_legend
            if app.legend_canvas.type(item) == "text"
        )
        traffic_words = "".join(
            app.legend_canvas.itemcget(item, "text")
            for item in traffic_legend
            if app.legend_canvas.type(item) == "text"
        )
        landmark_words = "".join(
            app.legend_canvas.itemcget(item, "text")
            for item in landmark_legend
            if app.legend_canvas.type(item) == "text"
        )
        self.assertIn("最优路径", search_words)
        self.assertIn("搜索树", search_words)
        self.assertIn("ALT", landmark_words)
        for state_label in ("正常", "缓行", "拥堵", "事故", "封闭"):
            self.assertIn(state_label, traffic_words)

        app.run_demo()
        replay = app.demo_replay
        self.assertIsNotNone(replay)
        self.assertEqual(replay.current_index, 0)
        self.assertGreater(replay.total_steps, 10)
        self.assertIn("search-open", artist_gids(app.search_artists))
        self.assertNotIn("final-route", artist_gids(app.search_artists))
        self.assertNotIn("final-route", artist_gids(app.overlay_artists))
        self.assertNotIn("auto-route", artist_gids(app.overlay_artists))
        source = app.session.source
        open_rows = app.open_tree.get_children()
        self.assertEqual(len(open_rows), 1)
        self.assertEqual(app.open_tree.item(open_rows[0], "values")[1], f"#{source}")

        app.demo_next()
        self.assertEqual(replay.current_index, 1)
        first_step = app.demo_result["steps"][0]
        self.assertEqual(first_step["node"], app.demo_result["expansion_order"][0])
        closed_rows = app.closed_tree.get_children()
        self.assertEqual(len(closed_rows), 1)
        self.assertEqual(app.closed_tree.item(closed_rows[0], "values")[1], f"#{first_step['node']}")
        first_open_row = app.open_tree.get_children()[0]
        self.assertEqual(app.open_tree.item(first_open_row, "values")[0], "出队")
        self.assertIn("popped", app.open_tree.item(first_open_row, "tags"))
        snapshot_step1 = replay.state_snapshot()

        app.demo_next()
        self.assertEqual(replay.current_index, 2)
        app.demo_prev()
        self.assertEqual(replay.current_index, 1)
        self.assertEqual(replay.state_snapshot(), snapshot_step1)
        app.demo_prev()
        self.assertEqual(replay.current_index, 0)
        self.assertEqual(set(replay.open_best), {source})
        self.assertEqual(replay.closed, {})
        app.demo_next()
        self.assertEqual(replay.state_snapshot(), snapshot_step1)

        total = replay.total_steps
        replay.go_to(total - 1)
        app._refresh_demo_view()
        self.assertTrue(replay.found)
        self.assertFalse(replay.route_visible)
        self.assertNotIn("final-route", artist_gids(app.search_artists))
        self.assertNotIn("auto-route", artist_gids(app.overlay_artists))

        app.demo_next()
        self.assertTrue(replay.is_complete)
        self.assertTrue(replay.route_visible)
        final_gids = artist_gids(app.search_artists)
        for expected_gid in (
            "search-checked",
            "search-tree",
            "search-open",
            "search-closed",
            "search-current",
            "final-route",
            "final-route-casing",
        ):
            self.assertIn(expected_gid, final_gids)
        self.assertNotIn("auto-route", artist_gids(app.overlay_artists))
        self.assertIn("到达终点", app.status_var.get())

        app.demo_prev()
        self.assertEqual(replay.current_index, total - 1)
        self.assertFalse(replay.route_visible)
        self.assertNotIn("final-route", artist_gids(app.search_artists))

    def test_map_landmarks_are_labeled_and_clickable_for_start_and_end(self):
        app = self.app
        self.assertEqual(len(app.landmarks), 5)
        self.assertEqual(
            {landmark.name for landmark in app.landmarks},
            {"拉帕拱门", "弗拉门戈公园", "糖面包山（乌尔卡）", "里约艺术博物馆", "明日博物馆"},
        )
        overlay_gids = artist_gids(app.overlay_artists)
        self.assertIn("map-landmark", overlay_gids)
        label_texts = [
            artist.get_text()
            for artist in app.overlay_artists
            if (artist.get_gid() or "").startswith("map-landmark-label-")
        ]
        self.assertEqual(set(label_texts), {landmark.name for landmark in app.landmarks})

        first = app.landmarks[0]
        self.assertEqual(app.node_label(first.node), first.name)
        app.set_tool("source")
        px, py = app.ax.transData.transform((first.x, first.y))
        app.on_press(
            SimpleNamespace(
                inaxes=app.ax,
                xdata=first.x,
                ydata=first.y,
                x=float(px),
                y=float(py),
                button=1,
            )
        )
        self.assertEqual(app.session.source, first.node)
        self.assertEqual(app.source_var.get(), first.name)
        self.assertEqual(app.interaction_var.get(), "pan")

        second = app.landmarks[1]
        self.assertEqual(app.node_label(second.node), second.name)
        app.set_tool("target")
        px, py = app.ax.transData.transform((second.x, second.y))
        app.on_press(
            SimpleNamespace(
                inaxes=app.ax,
                xdata=second.x,
                ydata=second.y,
                x=float(px),
                y=float(py),
                button=1,
            )
        )
        self.assertEqual(app.session.target, second.node)
        self.assertEqual(app.target_var.get(), second.name)
        self.assertEqual(app.interaction_var.get(), "pan")

    def test_step_slider_drag_jumps_to_any_n_and_updates_tables_and_layers(self):
        app = self.app
        app.set_heuristic("alt")
        app.run_demo()
        replay = app.demo_replay
        self.assertIsNotNone(replay)
        total = replay.total_steps
        self.assertGreater(total, 12)
        target = max(2, min(total - 3, total // 2))
        app._draw_step_slider()
        left, right = app._slider_left, app._slider_right

        def x_for(index: int) -> float:
            return left + (right - left) * index / total

        # Start playing first; dragging must pause old playback and jump to n.
        app.speed_var.set("8×")
        app.on_speed_selected()
        app.demo_play()
        self.assertTrue(app._playing)
        drag_x = x_for(target)
        app._on_step_slider_press(SimpleNamespace(x=drag_x))
        self.assertFalse(app._playing)
        self.assertIsNone(app._play_after_id)
        app._on_step_slider_drag(SimpleNamespace(x=drag_x))
        self.assertEqual(app._slider_pending_step, target)
        app._on_step_slider_release(SimpleNamespace(x=drag_x))
        self.root.update_idletasks()

        self.assertIsNone(app._slider_pending_step)
        self.assertIsNone(app._slider_after_id)
        self.assertEqual(replay.current_index, target)
        self.assertEqual(replay.closed_count, target)
        self.assertEqual(replay.current_node, app.demo_result["expansion_order"][target - 1])
        self.assertEqual(app.step_var.get(), f"步骤 {target:,} / {total:,}")
        self.assertIn("已定位", app.status_var.get())
        closed_rows = app.closed_tree.get_children()
        self.assertEqual(int(app.closed_tree.item(closed_rows[0], "values")[0].replace(",", "")), target)
        open_rows = app.open_tree.get_children()
        self.assertEqual(app.open_tree.item(open_rows[0], "values")[0], "出队")
        self.assertEqual(
            app.open_tree.item(open_rows[0], "values")[1],
            f"#{replay.current_node}",
        )
        self.assertIn(f"#{replay.current_node}", app.record_title_var.get())
        self.assertIn(f"步 {target:,}", app.record_title_var.get())
        search_gids = artist_gids(app.search_artists)
        self.assertIn("search-tree", search_gids)
        self.assertIn("search-open", search_gids)
        self.assertIn("search-closed", search_gids)
        self.assertIn("search-current", search_gids)
        self.assertNotIn("final-route", search_gids)

        # Resume continuous playback from the dragged position.
        app.speed_var.set("8×")
        app.on_speed_selected()
        app.demo_play()
        self.assertTrue(self.wait_until(lambda: replay.current_index > target))
        app.demo_pause()
        self.assertFalse(app._playing)

        # Drag straight to the end: final path appears only at the final step.
        end_x = x_for(total)
        app._on_step_slider_press(SimpleNamespace(x=end_x))
        app._on_step_slider_drag(SimpleNamespace(x=end_x))
        app._on_step_slider_release(SimpleNamespace(x=end_x))
        self.root.update_idletasks()
        self.assertEqual(replay.current_index, total)
        self.assertTrue(replay.is_complete)
        self.assertTrue(replay.route_visible)
        self.assertIn("final-route", artist_gids(app.search_artists))
        self.assertIn("到达终点", app.status_var.get())

        # Drag back to step 0: state and map layers return to the initial Open.
        start_x = x_for(0)
        app._on_step_slider_press(SimpleNamespace(x=start_x))
        app._on_step_slider_drag(SimpleNamespace(x=start_x))
        app._on_step_slider_release(SimpleNamespace(x=start_x))
        self.root.update_idletasks()
        self.assertEqual(replay.current_index, 0)
        self.assertEqual(replay.closed_count, 0)
        self.assertEqual(replay.open_count, 1)
        self.assertNotIn("final-route", artist_gids(app.search_artists))
        self.assertEqual(app.step_var.get(), f"步骤 0 / {total:,}")

    def test_open_closed_tables_are_sorted_truncated_highlighted_and_show_stale_skip(self):
        app = self.app
        app.run_demo()
        replay = app.demo_replay
        steps = app.demo_result["steps"]
        stale_step = next(step for step in steps if step["skipped_stale"])
        dec_step = None
        for _ in range(replay.total_steps):
            replay.forward()
            step = replay.current_step
            decreased_nodes = {
                int(update["node"])
                for update in step["updates"]
                if update["action"] == "decrease"
            }
            if not decreased_nodes:
                continue
            if replay.open_count <= OPEN_TABLE_LIMIT or replay.closed_count <= CLOSED_TABLE_LIMIT:
                continue
            top_nodes = {int(record["node"]) for record in replay.top_open(OPEN_TABLE_LIMIT)}
            if decreased_nodes & top_nodes:
                dec_step = step
                break
        self.assertIsNotNone(dec_step)
        app._refresh_demo_view()
        self.assertGreater(replay.open_count, OPEN_TABLE_LIMIT)
        self.assertGreater(replay.closed_count, CLOSED_TABLE_LIMIT)
        self.assertIn(f"显示前 {OPEN_TABLE_LIMIT}", app.open_count_var.get())
        self.assertIn(f"最近 {CLOSED_TABLE_LIMIT}", app.closed_count_var.get())

        open_rows = app.open_tree.get_children()
        self.assertEqual(len(open_rows), OPEN_TABLE_LIMIT + 1)
        self.assertEqual(app.open_tree.item(open_rows[0], "values")[0], "出队")
        self.assertIn("popped", app.open_tree.item(open_rows[0], "tags"))

        candidate_rows = open_rows[1:]
        f_values = [float(app.open_tree.item(row, "values")[4]) for row in candidate_rows]
        self.assertEqual(f_values, sorted(f_values))
        expected_top = replay.top_open(OPEN_TABLE_LIMIT)
        self.assertEqual(len(candidate_rows), len(expected_top))
        for row, record in zip(candidate_rows, expected_top):
            values = app.open_tree.item(row, "values")
            self.assertEqual(values[1], f"#{record['node']}")
            self.assertAlmostEqual(float(values[2]), record["g"], places=1)
            self.assertAlmostEqual(float(values[3]), record["h"], places=1)
            self.assertAlmostEqual(float(values[4]), record["f"], places=1)
            expected_parent = "—" if record["parent"] is None else f"#{record['parent']}"
            self.assertEqual(values[5], expected_parent)
        decreased_rows = [
            row for row in candidate_rows
            if app.open_tree.item(row, "values")[0] == "降低"
        ]
        self.assertTrue(decreased_rows)
        for row in decreased_rows:
            self.assertIn("decreased", app.open_tree.item(row, "tags"))

        closed_rows = app.closed_tree.get_children()
        self.assertEqual(len(closed_rows), CLOSED_TABLE_LIMIT)
        self.assertEqual(int(app.closed_tree.item(closed_rows[0], "values")[0].replace(",", "")), dec_step["index"])
        self.assertIn("latest", app.closed_tree.item(closed_rows[0], "tags"))
        self.assertIn(f"#{dec_step['node']}", app.record_title_var.get())
        self.assertIn("parent", app.record_title_var.get())
        self.assertIn("g ", app.record_detail_var.get())
        self.assertIn("h ", app.record_detail_var.get())
        self.assertIn("f ", app.record_detail_var.get())
        self.assertIn("出边检查", app.edge_log_var.get())
        self.assertTrue(app.stale_var.get().startswith("跳过旧项"))

        replay.go_to(stale_step["index"])
        app._refresh_demo_view()
        stale_text = app.stale_var.get()
        self.assertTrue(stale_text.startswith("跳过旧项 "))
        self.assertNotEqual(stale_text, "跳过旧项 0")
        self.assertTrue("已入 Closed" in stale_text or "已过期" in stale_text)
        popped_row = app.open_tree.get_children()[0]
        self.assertEqual(app.open_tree.item(popped_row, "values")[0], "出队")

    def test_table_scrollbars_and_row_click_show_node_records(self):
        app = self.app
        app.run_demo()
        replay = app.demo_replay
        for _ in range(replay.total_steps):
            replay.forward()
            if replay.open_count > OPEN_TABLE_LIMIT and replay.closed_count > CLOSED_TABLE_LIMIT:
                break
        app._refresh_demo_view()

        self.assertEqual(str(app.open_tree.cget("selectmode")), "browse")
        self.assertEqual(str(app.closed_tree.cget("selectmode")), "browse")
        self.assertTrue(app.open_tree.cget("yscrollcommand"))
        self.assertTrue(app.closed_tree.cget("yscrollcommand"))
        self.assertTrue(app.open_scroll.winfo_exists())
        self.assertTrue(app.closed_scroll.winfo_exists())
        self.assertTrue(app.open_tree.bind("<ButtonRelease-1>"))
        self.assertTrue(app.closed_tree.bind("<ButtonRelease-1>"))

        older_node = replay.closed_order[-2]
        older_record = replay.closed[older_node]
        older_step = replay.steps[older_record["step"] - 1]
        app._show_node_record(older_node)
        self.assertTrue(app.record_title_var.get().startswith("查看 Closed"))
        self.assertIn(f"#{older_node}", app.record_title_var.get())
        self.assertIn("parent", app.record_title_var.get())
        self.assertIn(f"步 {older_record['step']:,}", app.record_title_var.get())
        self.assertIn(f"g {older_record['g']:.1f}", app.record_detail_var.get())
        self.assertIn(f"h {older_record['h']:.1f}", app.record_detail_var.get())
        self.assertIn(f"f {older_record['f']:.1f}", app.record_detail_var.get())
        self.assertEqual(app.edge_log_var.get(), app._format_edge_log(older_step))
        self.assertEqual(app.stale_var.get(), app._format_stale_log(older_step))

        open_node = next(iter(replay.open_best))
        open_record = replay.open_best[open_node]
        app._show_node_record(open_node)
        self.assertTrue(app.record_title_var.get().startswith("查看 Open"))
        self.assertIn(f"#{open_node}", app.record_title_var.get())
        self.assertIn("parent", app.record_title_var.get())
        self.assertIn(f"g {open_record['g']:.1f}", app.record_detail_var.get())
        self.assertIn(f"h {open_record['h']:.1f}", app.record_detail_var.get())
        self.assertIn(f"f {open_record['f']:.1f}", app.record_detail_var.get())
        self.assertIn("尚未扩展", app.edge_log_var.get())

        # Refreshing tables returns the record card to the current step.
        app.update_demo_tables()
        self.assertTrue(app.record_title_var.get().startswith("当前节点"))
        self.assertIn(f"#{replay.current_node}", app.record_title_var.get())

    def test_play_pause_resume_speed_and_stop_on_completion(self):
        app = self.app
        app.set_heuristic("alt")
        app.run_demo()
        replay = app.demo_replay
        self.assertGreater(replay.total_steps, 8)
        app.speed_var.set("4×")
        app.on_speed_selected()
        app.demo_play()
        self.assertTrue(app._playing)
        self.assertTrue(self.wait_until(lambda: replay.current_index >= 1))
        self.assertFalse(replay.is_complete)
        app.demo_pause()
        paused_at = replay.current_index
        self.assertFalse(app._playing)
        self.assertIsNone(app._play_after_id)
        self.assertIn("已暂停", app.status_var.get())
        time.sleep(0.16)
        self.root.update()
        self.assertEqual(replay.current_index, paused_at)

        # Change speed while playing and resume from the paused step.
        app.speed_var.set("8×")
        app.on_speed_selected()
        app.demo_play()
        self.assertTrue(app._playing)
        self.assertTrue(self.wait_until(lambda: replay.current_index > paused_at))
        app.speed_var.set("4×")
        app.on_speed_selected()
        self.assertTrue(app._playing)
        self.assertIsNotNone(app._play_after_id)
        app.demo_pause()
        self.assertFalse(app._playing)

        # Finish the remaining two steps at the fastest speed.
        app.speed_var.set("8×")
        app.on_speed_selected()
        replay.go_to(max(0, replay.total_steps - 2))
        app._refresh_demo_view()
        app.demo_play()
        self.assertTrue(
            self.wait_until(
                lambda: replay.is_complete and not app._playing and app._play_after_id is None
            )
        )
        self.assertIsNone(app._play_after_id)
        self.assertFalse(app._playing)
        self.assertIn("final-route", artist_gids(app.search_artists))
        self.assertIn("到达终点", app.status_var.get())

    def test_timer_invalidation_on_traffic_undo_clear_endpoint_and_map_change(self):
        app = self.app

        def assert_invalidated(generation: int):
            self.assertIsNone(app.demo_replay)
            self.assertIsNone(app.demo_result)
            self.assertFalse(app._playing)
            self.assertIsNone(app._play_after_id)
            self.assertIsNone(app._slider_after_id)
            self.assertIsNone(app._slider_pending_step)
            stale_generation = generation
            app._play_tick(stale_generation)
            self.assertIsNone(app.demo_replay)
            time.sleep(0.08)
            self.root.update()
            self.assertIsNone(app.demo_replay)
            self.assertIsNone(app._play_after_id)

        # Traffic edit
        generation = self.start_playing()
        group = int(app.data.edge_group[app.session.route_edges[len(app.session.route_edges) // 2]])
        replay = app.demo_replay
        slider_x = app._slider_left + (app._slider_right - app._slider_left) * (replay.total_steps // 3) / replay.total_steps
        app._on_step_slider_press(SimpleNamespace(x=slider_x))
        app._on_step_slider_drag(SimpleNamespace(x=slider_x))
        self.assertIsNotNone(app._slider_after_id)
        app.state_var.set("congested")
        app.apply_road_state(group)
        assert_invalidated(generation)
        self.assertIn("auto-route", artist_gids(app.overlay_artists))
        self.assertTrue(app.session.route_valid)

        # Undo
        generation = self.start_playing()
        app.undo()
        assert_invalidated(generation)
        self.assertNotIn(group, app.session.road_overrides)

        # Clear state (there is a manual state to clear here)
        app.state_var.set("congested")
        app.apply_road_state(group)
        self.assertTrue(app.session.road_overrides or app.session.regions)
        generation = self.start_playing()
        app.clear_all()
        assert_invalidated(generation)
        self.assertFalse(app.session.road_overrides)
        self.assertFalse(app.session.regions)

        # Endpoint change
        other = next(
            int(node) for node in range(app.data.node_count)
            if int(node) != app.session.source and len(app.data.out_edges[int(node)]) > 0
        )
        generation = self.start_playing()
        app.set_endpoint("source", other)
        assert_invalidated(generation)
        self.assertFalse(app.session.route_valid)

        # Reset route before testing map switch during playback.
        app.run_search()
        generation = self.start_playing()
        app.load_map("heu_harbin", autoroute=True)
        assert_invalidated(generation)
        self.assertEqual(app.data.id, "heu_harbin")
        self.assertTrue(app.session.route_valid)

        # Restore Rio for any following tests.
        app.load_map("rio", autoroute=True)
        self.root.update_idletasks()

    def test_heuristic_switch_shows_both_stats_and_keeps_optimal_cost(self):
        app = self.app
        app.set_heuristic("base")
        app.run_demo()
        self.assertEqual(set(app.demo_stats), {"base", "alt"})
        index = get_landmark_index(app.data)
        for mode in ("base", "alt"):
            direct = search_lab(
                app.data,
                app.session,
                app.session.source,
                app.session.target,
                heuristic=mode,
                landmark_index=index if mode == "alt" else None,
            )
            self.assertEqual(app.demo_stats[mode]["expanded"], direct["expanded"])
            self.assertAlmostEqual(app.demo_stats[mode]["runtime_ms"], direct["runtime_ms"], delta=25.0)
            self.assertTrue(app.demo_stats[mode]["found"])
        self.assertIn("扩展", app.base_stat_var.get())
        self.assertIn("ms", app.base_stat_var.get())
        self.assertIn("扩展", app.alt_stat_var.get())
        self.assertIn("ms", app.alt_stat_var.get())
        self.assertIn("5 地标", app.landmark_var.get())
        self.assertIn("预计算", app.landmark_var.get())
        self.assertEqual(len(app.demo_landmarks), 5)
        self.assertAlmostEqual(app.demo_result["time_s"], app.session.route_time_s, places=5)

        base_expanded = app.demo_stats["base"]["expanded"]
        alt_expanded = app.demo_stats["alt"]["expanded"]
        self.assertLess(alt_expanded, base_expanded)
        app.set_heuristic("alt")
        self.assertEqual(app.heuristic_var.get(), "alt")
        self.assertIsNotNone(app.demo_replay)
        self.assertEqual(app.demo_replay.current_index, 0)
        self.assertEqual(app.demo_result["heuristic"], "alt")
        self.assertAlmostEqual(app.demo_result["time_s"], app.session.route_time_s, places=5)
        self.assertEqual(app.heuristic_buttons["alt"].cget("bg"), ACCENT)
        self.assertIn("扩展", app.alt_stat_var.get())
        self.assertIn("ms", app.alt_stat_var.get())

    def test_weather_controls_replan_undo_clear_and_invalidate_demo(self):
        app = self.app
        self.assertEqual(
            [app.weather_buttons[key].cget("text") for key in ("clear", "rain", "fog", "snow")],
            ["晴", "雨", "大雾", "冰雪"],
        )
        self.assertEqual(app.session.weather, "clear")
        self.assertEqual(app.weather_var.get(), "clear")
        self.assertIn("晴", app.weather_badge_var.get())
        baseline_time = app.session.route_time_s

        app.weather_buttons["rain"].invoke()
        self.root.update_idletasks()
        self.assertEqual(app.session.weather, "rain")
        self.assertEqual(app.weather_var.get(), "rain")
        self.assertIn("雨", app.weather_badge_var.get())
        self.assertTrue(app.session.route_valid)
        self.assertGreater(app.session.route_time_s, baseline_time)
        self.assertIn("雨", app.status_var.get())
        self.assertIsNone(app.demo_replay)
        rain_time = app.session.route_time_s

        # Change weather while continuous playback is active: old timers die.
        app.set_heuristic("alt")
        app.run_demo()
        app.speed_var.set("8×")
        app.on_speed_selected()
        app.demo_play()
        self.assertTrue(app._playing)
        generation = app._play_generation
        app.weather_buttons["snow"].invoke()
        self.root.update_idletasks()
        self.assertEqual(app.session.weather, "snow")
        self.assertEqual(app.weather_var.get(), "snow")
        self.assertIn("冰雪", app.weather_badge_var.get())
        self.assertIsNone(app.demo_replay)
        self.assertFalse(app._playing)
        self.assertIsNone(app._play_after_id)
        self.assertIsNone(app._slider_after_id)
        self.assertIsNone(app._slider_pending_step)
        self.assertGreater(app.session.route_time_s, rain_time)
        self.assertIn("冰雪", app.status_var.get())
        app._play_tick(generation)
        time.sleep(0.08)
        self.root.update()
        self.assertIsNone(app.demo_replay)

        app.undo()
        self.root.update_idletasks()
        self.assertEqual(app.session.weather, "rain")
        self.assertEqual(app.weather_var.get(), "rain")
        self.assertIn("雨", app.weather_badge_var.get())
        self.assertAlmostEqual(app.session.route_time_s, rain_time, places=4)

        # Clearing risk restores clear weather as well as manual road states.
        app.clear_all()
        self.root.update_idletasks()
        self.assertEqual(app.session.weather, "clear")
        self.assertEqual(app.weather_var.get(), "clear")
        self.assertIn("晴", app.weather_badge_var.get())
        self.assertTrue(app.session.route_valid)
        self.assertAlmostEqual(app.session.route_time_s, baseline_time, places=4)
        self.assertIn("清除", app.status_var.get())

        # A new map starts with its own clear-weather scenario.
        app.weather_buttons["fog"].invoke()
        self.root.update_idletasks()
        self.assertEqual(app.session.weather, "fog")
        app.load_map("heu_harbin", autoroute=False)
        self.root.update_idletasks()
        self.assertEqual(app.data.id, "heu_harbin")
        self.assertEqual(app.session.weather, "clear")
        self.assertEqual(app.weather_var.get(), "clear")
        self.assertIn("晴", app.weather_badge_var.get())
        self.assertIsNone(app.demo_replay)
        app.load_map("rio", autoroute=True)
        self.root.update_idletasks()

    def test_unreachable_demo_completes_without_final_path(self):
        app = self.app
        source = app.session.source
        for group in {int(app.data.edge_group[edge]) for edge in app.data.out_edges[source]}:
            app.session.set_road(group, "closed")
        app.session._state_changed()
        app.run_search()
        self.assertFalse(app.session.route_valid)
        self.assertIn("无法到达终点", app.status_var.get())

        app.run_demo()
        replay = app.demo_replay
        self.assertIsNotNone(replay)
        self.assertFalse(app.demo_result["found"])
        self.assertIn("不可达", app.base_stat_var.get())
        self.assertIn("不可达", app.alt_stat_var.get())
        app.demo_next()
        self.assertTrue(replay.is_complete)
        self.assertFalse(replay.route_visible)
        self.assertIn("无法到达终点", app.status_var.get())
        self.assertNotIn("final-route", artist_gids(app.search_artists))
        self.assertNotIn("final-route", artist_gids(app.overlay_artists))


if __name__ == "__main__":
    unittest.main(verbosity=2)

