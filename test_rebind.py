#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Тесты режима --rebind и side-aware отслеживания клавиш.

Проверяют:
  * гашение гонки нажатий: ПЕРЕД КАЖДЫМ захватом (_capture_combo_side_aware)
    выполняется ожидание полного отпускания Enter/Alt/Alt Gr/Ctrl/Shift +
    пауза 0.25 с + вычитка буфера консоли (msvcrt.kbhit/getch);
  * подтверждение идёт «сырым» чтением клавиши (Y/Enter — подтвердить,
    N/Esc — переназначить заново), БЕЗ текстового input() и без эха;
  * застрявший в буфере консоли Enter не проваливается в следующий захват
    (иначе hotkey_clean мгновенно становился бы 'enter');
  * левые и правые Ctrl/Alt/Shift РАЗЛИЧАЮТСЯ: захват возвращает side-aware
    имена ('right ctrl' не схлопывается в 'ctrl'), а проверка удержания
    сверяет точные имена — левый Ctrl+S/Ctrl+C не запускает запись,
    если назначен right ctrl.

Запуск:  .venv\\Scripts\\python.exe test_rebind.py
"""

from __future__ import annotations

import builtins
import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import voice  # noqa: E402  (импортируется из .venv с зависимостями проекта)


def _ev(name, scan_code, up=False):
    """Событие клавиатуры, как его отдаёт keyboard.hook()."""
    return SimpleNamespace(event_type="up" if up else "down",
                           name=name, scan_code=scan_code)


def _combo_events(keys):
    """События для комбинации keys = [(name, scan_code), ...]:
    нажатия всех клавиш + отпускание последней (завершение захвата
    происходит на ПЕРВОМ KEY_UP — как в keyboard.read_hotkey())."""
    events = [_ev(name, sc) for name, sc in keys]
    name, sc = keys[-1]
    events.append(_ev(name, sc, up=True))
    return events


class FakeKeyboard:
    """Замена модуля keyboard: hook() регистрирует callback'и. Глобальный
    хук отслеживания — voice._track_key_event (события в него подаются
    вручную через feed(), как физически удерживаемые клавиши). Хук захвата
    получает сразу заранее заданные события (self._combos)."""

    def __init__(self, combos=None):
        self._combos = [list(c) for c in (combos or [])]
        self.hooks = []               # зарегистрированные callback'и
        self.captures = 0             # сколько хуков захвата зарегистрировано
        self.unhook_calls = 0
        self.is_pressed_queries = []

    def hook(self, callback, suppress=False):
        self.hooks.append(callback)
        if callback is voice._track_key_event:
            return callback           # хук отслеживания: события через feed()
        self.captures += 1
        if not self._combos:
            raise AssertionError("хук захвата зарегистрирован, но события не заданы")
        for event in self._combos.pop(0):
            callback(event)
        return callback

    def unhook(self, handle):
        self.unhook_calls += 1
        try:
            self.hooks.remove(handle)
        except ValueError:
            pass

    def feed(self, event):
        """Доставляет событие всем зарегистрированным хукам."""
        for callback in list(self.hooks):
            callback(event)

    def is_pressed(self, key):
        self.is_pressed_queries.append(key)
        return False


class FakeMsvcrt:
    """Замена msvcrt: «грязный» буфер консоли (stale) + приходящие нажатия
    подтверждения (confirm). Как и настоящий getch(), ничего не печатает."""

    def __init__(self, stale=b"", confirm=b""):
        self._stale = bytearray(stale)
        self._confirm = bytearray(confirm)
        self.flushed = bytearray()     # что съел flush буфера
        self.confirm_read = bytearray()  # что прочитало подтверждение
        self.flush_rounds = 0          # сколько раз flush дошёл до пустого буфера

    def kbhit(self):
        if not self._stale:
            self.flush_rounds += 1  # flush-цикл дошёл до пустого буфера
        return bool(self._stale)

    def getch(self):
        if self._stale:
            ch = bytes([self._stale.pop(0)])
            self.flushed += ch
            return ch
        if not self._confirm:
            raise AssertionError("getch вызван без нажатия — проверка провалена")
        ch = bytes([self._confirm.pop(0)])
        self.confirm_read += ch
        return ch


class FakeTime:
    """Замена time внутри voice: sleep только записывается; on_sleep(sec) —
    колбэк для симуляции запоздалого отпускания клавиш."""

    def __init__(self, on_sleep=None):
        self.slept = []
        self._on_sleep = on_sleep

    def sleep(self, sec):
        self.slept.append(sec)
        if self._on_sleep is not None:
            self._on_sleep(sec)


class RebindTestBase(unittest.TestCase):
    BASE_CFG = {"hotkey_raw": "f9", "hotkey_clean": "ctrl+f9"}

    def setUp(self):
        self._saved = {name: getattr(voice, name) for name in
                       ("keyboard", "msvcrt", "time", "load_config", "save_config")}
        self._saved_hook_state = (voice._hook_installed,
                                  set(voice._pressed_side_keys))
        self._saved_input = builtins.input
        # Текстовый input() в --rebind быть не должно вовсе:
        builtins.input = self._forbid_input
        # Side-aware отслеживание в каждом тесте — с чистого листа:
        voice._hook_installed = False
        voice._pressed_side_keys.clear()
        self.stdout = io.StringIO()
        self.addCleanup(self._restore)
        self.saved_cfg = None

    def _restore(self):
        for name, value in self._saved.items():
            setattr(voice, name, value)
        installed, pressed = self._saved_hook_state
        voice._hook_installed = installed
        voice._pressed_side_keys.clear()
        voice._pressed_side_keys.update(pressed)
        builtins.input = self._saved_input

    @staticmethod
    def _forbid_input(*args, **kwargs):
        raise AssertionError("в --rebind не должно быть текстового input()")

    def install(self, kb, ms, tm):
        voice.keyboard = kb
        voice.msvcrt = ms
        voice.time = tm
        base_cfg = dict(self.BASE_CFG)
        voice.load_config = lambda: dict(base_cfg)

        def fake_save(cfg):
            self.saved_cfg = dict(cfg)

        voice.save_config = fake_save

    def run_rebind(self):
        with contextlib.redirect_stdout(self.stdout):
            return voice.rebind_mode()


class TestRebindRaceFix(RebindTestBase):
    F9_COMBO = [("f9", 67)]
    CTRL_F9_COMBO = [("ctrl", 29), ("f9", 67)]

    def test_flush_before_each_capture_and_save(self):
        """Перед каждым захватом — ожидание + пауза 0.25 + вычитка буфера;
        застрявший Enter съедается flush'ем, а не следующим захватом."""
        kb = FakeKeyboard(combos=[_combo_events(self.F9_COMBO),
                                  _combo_events(self.CTRL_F9_COMBO)])
        ms = FakeMsvcrt(stale=b"\r\xd0\xbb", confirm=b"yy")
        tm = FakeTime()
        self.install(kb, ms, tm)

        self.assertEqual(self.run_rebind(), 0)

        self.assertEqual(kb.captures, 2)
        # flush буфера — ровно по разу на каждый захват:
        self.assertEqual(ms.flush_rounds, 2)
        # «грязный» Enter из буфера вычитан, а не провалился дальше:
        self.assertEqual(bytes(ms.flushed), b"\r\xd0\xbb")
        # подтверждение прочитано «сырым» getch:
        self.assertEqual(bytes(ms.confirm_read), b"yy")
        # пауза 0.25 с после каждой проверки отпускания:
        self.assertEqual(tm.slept.count(0.25), 2)
        self.assertNotIn(0.05, tm.slept)  # клавиши не были зажаты
        # хук отслеживания установлен и не снят; хуки захвата — сняты:
        self.assertIn(voice._track_key_event, kb.hooks)
        self.assertEqual(kb.unhook_calls, 2)
        self.assertEqual(self.saved_cfg["hotkey_raw"], "f9")
        # захват side-aware: левый Ctrl сохраняется точною стороной:
        self.assertEqual(self.saved_cfg["hotkey_clean"], "left ctrl+f9")
        out = self.stdout.getvalue()
        self.assertIn("Y", out)
        self.assertIn("Esc", out)
        self.assertIn("РАЗЛИЧАЮТСЯ", out)

    def test_enter_still_held_delays_capture(self):
        """Если Enter подтверждения ещё физически зажат — захват ждёт
        отпускания (цикл с sleep(0.05)) и лишь потом пауза 0.25 с."""
        kb = FakeKeyboard(combos=[_combo_events(self.F9_COMBO),
                                  _combo_events(self.CTRL_F9_COMBO)])
        ms = FakeMsvcrt(confirm=b"yy")
        releases_left = [2]

        def on_sleep(sec):
            # через два опроса удержания Enter «физически» отпускается:
            if sec == 0.05 and releases_left[0] > 0:
                releases_left[0] -= 1
                if releases_left[0] == 0:
                    kb.feed(_ev("enter", 28, up=True))

        tm = FakeTime(on_sleep=on_sleep)
        self.install(kb, ms, tm)
        voice._ensure_key_hook()
        kb.feed(_ev("enter", 28))  # Enter подтверждения ещё зажат

        self.assertEqual(self.run_rebind(), 0)

        self.assertEqual(tm.slept[:2], [0.05, 0.05])  # два опроса удержания
        self.assertEqual(tm.slept.count(0.25), 2)
        self.assertEqual(kb.captures, 2)
        self.assertEqual(self.saved_cfg["hotkey_raw"], "f9")
        self.assertEqual(self.saved_cfg["hotkey_clean"], "left ctrl+f9")

    def test_esc_and_n_rebind_again(self):
        """Esc и N возвращают к повторному захвату той же команды."""
        kb = FakeKeyboard(combos=[
            _combo_events(self.F9_COMBO),
            _combo_events([("ctrl", 29), ("f8", 66)]),
            _combo_events([("f8", 66)]),
            _combo_events(self.CTRL_F9_COMBO),
        ])
        ms = FakeMsvcrt(confirm=b"\x1b" + b"n" + b"y" + b"y")
        tm = FakeTime()
        self.install(kb, ms, tm)

        self.assertEqual(self.run_rebind(), 0)

        self.assertEqual(kb.captures, 4)
        self.assertEqual(self.saved_cfg["hotkey_raw"], "f8")
        self.assertEqual(self.saved_cfg["hotkey_clean"], "left ctrl+f9")

    def test_enter_confirms_without_leak(self):
        """Enter тоже подтверждает; его байт съеден confirm-чтением,
        перед следующим захватом буфер вычищен."""
        kb = FakeKeyboard(combos=[_combo_events(self.F9_COMBO),
                                  _combo_events(self.CTRL_F9_COMBO)])
        ms = FakeMsvcrt(stale=b"\r", confirm=b"\r\r")
        tm = FakeTime()
        self.install(kb, ms, tm)

        self.assertEqual(self.run_rebind(), 0)

        # stale Enter вычитан flush'ем ДО захвата, confirm-чтение
        # получило только собственные нажатия подтверждения:
        self.assertEqual(bytes(ms.flushed), b"\r")
        self.assertEqual(bytes(ms.confirm_read), b"\r\r")
        self.assertEqual(ms.flush_rounds, 2)
        self.assertEqual(self.saved_cfg["hotkey_raw"], "f9")
        self.assertEqual(self.saved_cfg["hotkey_clean"], "left ctrl+f9")

    def test_special_key_prefix_skipped(self):
        """Двухбайтовые префиксы спецклавиш (стрелки, F-клавиши)
        не сбивают подтверждение."""
        kb = FakeKeyboard(combos=[_combo_events(self.F9_COMBO),
                                  _combo_events(self.CTRL_F9_COMBO)])
        ms = FakeMsvcrt(confirm=b"\xe0H" + b"y" + b"y")
        tm = FakeTime()
        self.install(kb, ms, tm)

        self.assertEqual(self.run_rebind(), 0)

        self.assertEqual(bytes(ms.confirm_read), b"\xe0Hyy")
        self.assertEqual(self.saved_cfg["hotkey_raw"], "f9")
        self.assertEqual(self.saved_cfg["hotkey_clean"], "left ctrl+f9")

    def test_side_aware_combo_saved(self):
        """Правый Ctrl захватывается КАК 'right ctrl' (не схлопывается
        в 'ctrl') и сохраняется в конфиг с точной стороной."""
        kb = FakeKeyboard(combos=[
            _combo_events([("right ctrl", 29), ("f9", 67)]),
            _combo_events([("f9", 67)]),
        ])
        ms = FakeMsvcrt(confirm=b"yy")
        tm = FakeTime()
        self.install(kb, ms, tm)

        self.assertEqual(self.run_rebind(), 0)

        # первый шаг — hotkey_raw (right ctrl+f9), второй — hotkey_clean (f9):
        self.assertEqual(self.saved_cfg["hotkey_raw"], "right ctrl+f9")
        self.assertEqual(self.saved_cfg["hotkey_clean"], "f9")


class TestSideAwareTracking(RebindTestBase):
    """Различение сторон: точные side-aware имена из keyboard.hook.
    Одних скан-кодов недостаточно — у левого и правого Ctrl один скан-код
    29, у левого и правого Alt — 56."""

    def _install_tracking(self, combos=None):
        kb = FakeKeyboard(combos=combos)
        self.install(kb, FakeMsvcrt(), FakeTime())
        voice._ensure_key_hook()
        return kb

    def test_right_ctrl_ignores_left_ctrl(self):
        """Кейс из задачи: назначен right ctrl — левый Ctrl+S / Ctrl+C
        (и левый Ctrl+F9) запись запускать НЕ должны."""
        kb = self._install_tracking()
        keys = ["right ctrl", "f9"]
        # Левый Ctrl + F9 — обычная печать:
        kb.feed(_ev("ctrl", 29))
        kb.feed(_ev("f9", 67))
        self.assertFalse(voice.combo_pressed(keys))
        self.assertFalse(voice._is_key_down("right ctrl"))
        self.assertTrue(voice._is_key_down("ctrl"))  # 'ctrl' = любая сторона
        # Правый Ctrl + F9 — запуск:
        kb.feed(_ev("right ctrl", 29))
        self.assertTrue(voice._is_key_down("right ctrl"))
        self.assertTrue(voice.combo_pressed(keys))
        # Отпускаем правый Ctrl — комбинация снята:
        kb.feed(_ev("right ctrl", 29, up=True))
        self.assertFalse(voice.combo_pressed(keys))

    def test_left_ctrl_ignores_right_ctrl(self):
        kb = self._install_tracking()
        kb.feed(_ev("right ctrl", 29))
        self.assertFalse(voice._is_key_down("left ctrl"))
        self.assertTrue(voice._is_key_down("right ctrl"))
        kb.feed(_ev("ctrl", 29))
        self.assertTrue(voice._is_key_down("left ctrl"))
        self.assertTrue(voice._is_key_down("ctrl"))

    def test_alt_and_alt_gr_sides(self):
        kb = self._install_tracking()
        kb.feed(_ev("alt", 56))          # левый Alt
        self.assertTrue(voice._is_key_down("left alt"))
        self.assertTrue(voice._is_key_down("alt"))
        self.assertFalse(voice._is_key_down("right alt"))
        self.assertFalse(voice._is_key_down("alt gr"))
        kb.feed(_ev("alt", 56, up=True))
        # AltGr — имя 'alt gr', спецскан-код 541 — это правая Alt:
        kb.feed(_ev("alt gr", 541))
        self.assertTrue(voice._is_key_down("right alt"))
        self.assertTrue(voice._is_key_down("alt gr"))
        self.assertTrue(voice._is_key_down("alt"))
        self.assertFalse(voice._is_key_down("left alt"))
        kb.feed(_ev("alt gr", 541, up=True))
        # Правый Alt (скан-код 56, extended — имя 'right alt'):
        kb.feed(_ev("right alt", 56))
        self.assertTrue(voice._is_key_down("right alt"))
        self.assertTrue(voice._is_key_down("alt gr"))  # alias
        self.assertFalse(voice._is_key_down("left alt"))

    def test_shift_sides(self):
        kb = self._install_tracking()
        kb.feed(_ev("shift", 42))        # левый Shift
        self.assertTrue(voice._is_key_down("left shift"))
        self.assertFalse(voice._is_key_down("right shift"))
        self.assertTrue(voice._is_key_down("shift"))
        kb.feed(_ev("shift", 42, up=True))
        kb.feed(_ev("right shift", 54))  # правый Shift
        self.assertTrue(voice._is_key_down("right shift"))
        self.assertTrue(voice._is_key_down("shift"))
        self.assertFalse(voice._is_key_down("left shift"))

    def test_event_key_name_mapping(self):
        """Точное отображение (имя, скан-код) события -> side-aware имя."""
        cases = [
            (("ctrl", 29), "left ctrl"),
            (("right ctrl", 29), "right ctrl"),
            ((None, 29), "left ctrl"),          # имя потерялось — скан-код
            (("alt", 56), "left alt"),
            (("right alt", 56), "right alt"),
            (("alt gr", 56), "right alt"),
            (("alt gr", 541), "right alt"),
            (("shift", 42), "left shift"),
            (("right shift", 54), "right shift"),
            (("f9", 67), "f9"),
            (("enter", 28), "enter"),
            (("+", 13), "plus"),
        ]
        for (name, sc), expected in cases:
            with self.subTest(name=name, scan_code=sc):
                self.assertEqual(voice._event_key_name(_ev(name, sc)), expected)

    def test_capture_combo_side_aware(self):
        """Захват через хук возвращает side-aware имена и снимает хук."""
        kb = FakeKeyboard(combos=[
            _combo_events([("right ctrl", 29), ("f9", 67)]),
        ])
        self.install(kb, FakeMsvcrt(), FakeTime())

        self.assertEqual(voice._capture_combo_side_aware(),
                         ["right ctrl", "f9"])
        self.assertEqual(kb.unhook_calls, 1)
        self.assertEqual(kb.hooks, [])  # хук захвата удалён

    def test_capture_stops_at_first_release(self):
        """Как read_hotkey(): захват завершается на ПЕРВОМ отпускании;
        более поздние события игнорируются."""
        kb = FakeKeyboard(combos=[
            [_ev("right ctrl", 29), _ev("f9", 67),
             _ev("f9", 67, up=True), _ev("right ctrl", 29, up=True)],
        ])
        self.install(kb, FakeMsvcrt(), FakeTime())

        self.assertEqual(voice._capture_combo_side_aware(),
                         ["right ctrl", "f9"])

    def test_capture_ignores_stray_release(self):
        """Отпущание без предшествующего нажатия («хвост» предыдущей
        клавиши) в захват не попадает."""
        kb = FakeKeyboard(combos=[
            [_ev("enter", 28, up=True),
             _ev("f9", 67), _ev("f9", 67, up=True)],
        ])
        self.install(kb, FakeMsvcrt(), FakeTime())

        self.assertEqual(voice._capture_combo_side_aware(), ["f9"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
