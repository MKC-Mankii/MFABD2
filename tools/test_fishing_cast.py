"""Offline checks for the fishing cast/hook flow.

两件事:
  1. 静态检查 base / playcover 的 Fishing.json —— 回归「Casting_Rod ↔ Move_Forward 自环
     把 run_task 永久卡死」这个 2026-09-29 的线上故障,以及新节点/参数/图片是否齐备;
  2. 用假 context 跑 FishingBot.cast_and_hook —— 相位轮询必须在上钩后立刻收手、
     在拿不到结果时按相位数量有界退出,绝不无限循环。
"""

import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- 静态检查
def load_pipeline(rel):
    with open(ROOT / rel, "r", encoding="utf-8") as f:
        return json.load(f)


class FishingPipelineLayoutTests(unittest.TestCase):
    def setUp(self):
        self.base = load_pipeline("assets/resource/base/pipeline/Fishing.json")
        self.pc = load_pipeline("assets/resource/playcover/pipeline/Fishing.json")

    def refs(self, node):
        """节点引用的所有节点名(next / on_error / interrupt / any_of / all_of)。"""
        out = []
        for key in ("next", "on_error", "interrupt", "any_of", "all_of"):
            val = node.get(key)
            if isinstance(val, str):
                out.append(val)
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, str):
                        out.append(item.replace("[JumpBack]", "").replace("[Anchor]", ""))
        return out

    def test_casting_rod_is_a_leaf_in_base(self):
        node = self.base["Casting_Rod"]
        for key in ("next", "on_error", "interrupt"):
            self.assertNotIn(key, node, f"Casting_Rod 不该再带 {key}:那正是挂死来源")

    def test_nothing_in_base_points_back_at_casting_rod(self):
        # 回归点:整个 base 里不能再有任何节点把 Casting_Rod 当后继 ——
        # 否则 agent 的一次 run_task(Casting_Rod) 又会被拽进环里出不来。
        for name, node in self.base.items():
            self.assertNotIn(
                "Casting_Rod",
                self.refs(node),
                f"{name} 仍指向 Casting_Rod,自环回来了",
            )

    def test_no_cycle_reachable_from_casting_rod(self):
        def walk(name, seen):
            self.assertNotIn(name, seen, f"从 Casting_Rod 可达的环里出现重复节点: {name}")
            node = self.base.get(name)
            if not node:
                return
            for nxt in self.refs(node):
                if nxt in self.base:
                    walk(nxt, seen | {name})

        walk("Casting_Rod", set())

    def test_playcover_keeps_the_ios_chain(self):
        node = self.pc["Casting_Rod"]
        self.assertEqual(node.get("next"), ["Detect_Took_Bait"])
        self.assertEqual(node.get("on_error"), ["Move_Forward"])
        self.assertEqual(node.get("custom_action"), "HoldCastGreen")

    def test_new_nodes_and_params_exist(self):
        line = self.base["Fishing_LineInWater"]
        self.assertEqual(line["recognition"], "TemplateMatch")
        self.assertTrue(line["green_mask"])
        for tpl in line["template"]:
            self.assertTrue((ROOT / "assets/resource/base/image" / tpl).exists(), tpl)

        phases = self.base["Fishing_Cast_Phases"]["attach"]["phases"]
        self.assertGreater(len(phases), 1)
        self.assertTrue(all(float(p) > 0 for p in phases))
        self.assertEqual(sorted(phases), phases, "相位应递增,便于日志里判断覆盖区间")


# ---------------------------------------------------------------- 行为检查
class _Job:
    def __init__(self, value=None):
        self.value = value

    def wait(self):
        return self

    def get(self):
        return self.value

    @property
    def succeeded(self):
        return True


class _Box:
    def __init__(self, box):
        self.box = box

    def __getitem__(self, i):
        return self.box[i]


class _Result:
    def __init__(self, hit=False, box=(500, 600, 10, 5)):
        self.hit = hit
        self.best_result = _Box(box) if hit else None
        self.all_results = [_Box(box)] if hit else []


class _Detail:
    def __init__(self, succeeded=True):
        self.status = types.SimpleNamespace(succeeded=succeeded)
        self.nodes = []


class _Controller:
    def __init__(self):
        self.clicks = []
        self.touch_down = 0
        self.touch_up = 0

    def post_screencap(self):
        return _Job(np.zeros((720, 1280, 3), dtype=np.uint8))

    def post_click(self, x, y, contact=0, pressure=1):
        self.clicks.append((int(x), int(y)))
        return _Job()

    def post_touch_down(self, x, y, contact=0, pressure=1):
        self.touch_down += 1
        return _Job()

    def post_touch_up(self, contact=0):
        self.touch_up += 1
        return _Job()

    def post_swipe(self, *a, **k):
        return _Job()


class _Context:
    """按脚本回话的假 context。"""

    def __init__(self, bar_after=None, line_in_water=True, task_returns_none=False, stop_after=None):
        self.controller = _Controller()
        self.tasker = types.SimpleNamespace(controller=self.controller, stopping=False)
        self.bar_after = bar_after          # 第几次提竿后进度条出现;None = 永不出现
        self.line_in_water = line_in_water
        self.task_returns_none = task_returns_none
        self.stop_after = stop_after
        self.press_count = 0
        self.task_calls = []
        self.phases_cfg = {"phases": [0.01, 0.01, 0.01], "cast_settle": 0.01, "bar_probe_wait": 0.01}

    # --- 节点读取 ---
    def get_node_object(self, name):
        if name == "Fishing_Cast_Phases":
            return types.SimpleNamespace(attach=dict(self.phases_cfg))
        return types.SimpleNamespace(attach=None)

    def get_node_data(self, name):
        if name == "Rec_FishMinigame_Cursor_Clr":
            return {"roi": [480, 602, 383, 20]}
        if name == "Casting_Rod":
            return {"target": [1130, 570]}
        if name == "Fishing_Minigame_Settle":
            return {"target": [640, 360]}
        return {}

    # --- 识别 ---
    def run_recognition(self, name, shot):
        if name == "Fishing_LineInWater":
            return _Result(self.line_in_water)
        bar = self.bar_after is not None and self.press_count >= self.bar_after
        if name == "Rec_FishMinigame_Cursor_Clr":
            return _Result(bar)
        if name == "Rec_FishMinigame_BlueZone_Clr":
            return _Result(bar)
        if name == "Rec_FishMinigame_YellowZone_Clr":
            return _Result(False)
        return _Result(False)

    # --- 任务 ---
    def run_task(self, name):
        self.task_calls.append(name)
        if self.stop_after is not None and len(self.task_calls) > self.stop_after:
            self.tasker.stopping = True
        if self.task_returns_none:
            return None
        return _Detail()


def load_agent_module():
    stubs = {}
    for name in ("maa", "maa.agent", "maa.agent.agent_server", "maa.custom_action", "maa.context"):
        stubs[name] = types.ModuleType(name)
    stubs["maa.agent.agent_server"].AgentServer = types.SimpleNamespace(
        custom_action=lambda _name: (lambda cls: cls)
    )
    stubs["maa.custom_action"].CustomAction = object
    stubs["maa.context"].Context = object
    with patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("fishing_agent_under_test", ROOT / "agent/fishing_agent.py")
        module = importlib.util.module_from_spec(spec)
        # 必须先登记再 exec:本模块在顶层用了 @dataclass,而 dataclasses 会回头查
        # sys.modules[cls.__module__](不登记就是 None → AttributeError)。
        sys.modules["fishing_agent_under_test"] = module
        try:
            spec.loader.exec_module(module)
        finally:
            sys.modules.pop("fishing_agent_under_test", None)
    return module


class CastAndHookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = load_agent_module()

    def make_bot(self, context=None, **kwargs):
        context = context if context is not None else _Context(**kwargs)
        bot = self.agent.FishingBot(context=context)
        bot.running = True
        bot.delay = lambda _s: None              # 相位只用于测试顺序,不真等

        # 只加计数,不替换实现 —— press_ms 那条用例要靠真正的 hook_press 走 touch_down/up
        original = bot.hook_press

        def counting_hook_press():
            context.press_count += 1
            original()

        bot.hook_press = counting_hook_press
        return bot, context

    def test_stops_as_soon_as_the_minigame_shows_up(self):
        bot, ctx = self.make_bot(bar_after=2, line_in_water=False)
        self.assertTrue(bot.cast_and_hook())
        self.assertEqual(ctx.press_count, 2, "上钩后不该再多点")
        self.assertEqual(ctx.task_calls, ["Casting_Rod", "Casting_Rod"],
                         "每次提竿前都要重新抛竿(上一次点空了=线被收回)")
        self.assertEqual(len(ctx.controller.clicks), 2)

    def test_skips_casting_when_the_line_is_already_in_the_water(self):
        bot, ctx = self.make_bot(bar_after=1, line_in_water=True)
        self.assertTrue(bot.cast_and_hook())
        self.assertEqual(ctx.task_calls, [], "线已在水里就不该再抛")
        self.assertEqual(ctx.press_count, 1)

    def test_no_hit_is_bounded_and_returns_false(self):
        bot, ctx = self.make_bot(bar_after=None, line_in_water=False)
        self.assertFalse(bot.cast_and_hook())
        self.assertEqual(ctx.press_count, 3, "相位用完即止,不能无线重试")
        self.assertEqual(len(ctx.task_calls), 3)

    def test_task_failure_aborts_without_spinning(self):
        bot, ctx = self.make_bot(bar_after=None, line_in_water=False, task_returns_none=True)
        self.assertFalse(bot.cast_and_hook())
        self.assertEqual(len(ctx.task_calls), 1, "run_task 起不来就该立刻退出")

    def test_stop_request_exits_the_phase_loop(self):
        bot, ctx = self.make_bot(bar_after=None, line_in_water=False, stop_after=1)
        self.assertFalse(bot.cast_and_hook())
        self.assertLessEqual(len(ctx.task_calls), 2, "用户点停止后必须尽快退出")

    def test_press_ms_uses_touch_down_up(self):
        ctx = _Context(bar_after=1, line_in_water=True)
        ctx.phases_cfg["press_ms"] = 200          # 必须在构造前落配置:bot 构造时一次性装载
        bot, ctx = self.make_bot(context=ctx)
        self.assertTrue(bot.cast_and_hook())
        self.assertEqual(ctx.controller.touch_down, 1)
        self.assertEqual(ctx.controller.touch_up, 1)
        self.assertEqual(ctx.controller.clicks, [], "press_ms>0 时不该再走 post_click")

    def test_empty_phase_list_falls_back_to_defaults(self):
        # 相位被清空(或配置写坏)时必须回落到 py 默认的相位表,而不是一竿不抛就收工
        empty = _Context(bar_after=None, line_in_water=True)
        empty.phases_cfg = {"phases": [], "cast_settle": 0.01, "bar_probe_wait": 0.0}
        bot, ctx = self.make_bot(context=empty)
        self.assertFalse(bot.cast_and_hook())
        self.assertEqual(ctx.press_count, len(self.agent._CAST_PHASES_DEFAULT["phases"]))


if __name__ == "__main__":
    unittest.main()
