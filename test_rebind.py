#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Тесты режима --rebind: гашение «хвостов» ввода между захватами клавиш.

Проверяют, что гонка нажатий Enter/символов погашена:
  * ПЕРЕД КАЖДЫМ keyboard.read_hotkey() выполняется ождание полного
    отпускания Enter/Alt/Alt Gr/Ctrl/Shift + пауза 0.25 с + вычитка
    буфера консоли (msvcrt.kbhit/getch);
  * подтверждение идёт «сырым» чтением клавиши (Y/Enter — подтвердить,
    N/Esc — переназначить заново), БЕЗ текстового input() и без эха;
  * застрявший в буфере консоли Enter не проваливается в следующий захват
    (иначе hotkey_clean мгновенно становился бы 'enter').

Запуск:  .venv\\Scripts\\python.exe test_rebind.py
"""

from __future__ import annotations

import builtins
import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import voice  # noqa: E402  (импортируется из .venv с зависимостями проекта)


class FakeKeyboard:
    """Замена модуля keyboard: read_hotkey отдаёт заданные комбинации,
    is_pressed имитирует физически удерживаемые клавиши."""

    def __init__(self, hotkeys, enter_held_polls=0):
        self._hotkeys = list(hotkeys)
        self._enter_held_polls = enter_held_polls
        self.read_hotkey_calls = 0
        self.is_pressed_queries = []

    def read_hotkey(self, suppress=False):
        self.read_hotkey_calls += 1
        if not self._hotkeys:
            raise AssertionError("read_hotkey вызван чаще, чем задано в тесте")
        return self._hotkeys.pop(0)

    def is_pressed(self, key):
        self.is_pressed_queries.append(key)
        if key == "enter" and self._enter_held_polls > 0:
            self._enter_held_polls -= 1
            return True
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
    """Замена time внутри voice: sleep только записывается."""

    def __init__(self):
        self.slept = []

    def sleep(self, sec):
        self.slept.append(sec)


class RebindTestBase(unittest.TestCase):
    BASE_CFG = {"hotkey_raw": "f9", "hotkey_clean": "ctrl+f9"}

    def setUp(self):
        self._saved = {name: getattr(voice, name) for name in
                       ("keyboard", "msvcrt", "time", "load_config", "save_config")}
        self._saved_input = builtins.input
        # Текстовый input() в --rebind быть не должно вовсе:
        builtins.input = self._forbid_input
        self.stdout = io.StringIO()
        self.addCleanup(self._restore)
        self.saved_cfg = None

    def _restore(self):
        for name, value in self._saved.items():
            setattr(voice, name, value)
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
    def test_flush_before_each_capture_and_save(self):
        """Перед каждым захватом — ожидание + пауза 0.25 + вычитка буфера;
        застрявший Enter съедается flush'ем, а не следующим read_hotkey()."""
        kb = FakeKeyboard(["f9", "ctrl+f9"])
        ms = FakeMsvcrt(stale=b"\r\xd0\xbb", confirm=b"yy")
        tm = FakeTime()
        self.install(kb, ms, tm)

        self.assertEqual(self.run_rebind(), 0)

        self.assertEqual(kb.read_hotkey_calls, 2)
        # flush буфера — ровно по разу на каждый захват:
        self.assertEqual(ms.flush_rounds, 2)
        # «грязный» Enter из буфера вычитан, а не провалился дальше:
        self.assertEqual(bytes(ms.flushed), b"\r\xd0\xbb")
        # подтверждение прочитано «сырым» getch:
        self.assertEqual(bytes(ms.confirm_read), b"yy")
        # пауза 0.25 с после каждой проверки отпускания:
        self.assertEqual(tm.slept.count(0.25), 2)
        self.assertNotIn(0.05, tm.slept)  # клавиши не были зажаты
        # опрашивались все пять guard-клавиш:
        self.assertEqual(set(kb.is_pressed_queries),
                         {"enter", "alt", "alt gr", "ctrl", "shift"})
        self.assertEqual(self.saved_cfg["hotkey_raw"], "f9")
        self.assertEqual(self.saved_cfg["hotkey_clean"], "ctrl+f9")
        out = self.stdout.getvalue()
        self.assertIn("Y", out)
        self.assertIn("Esc", out)

    def test_enter_still_held_delays_capture(self):
        """Если Enter подтверждения ещё физически зажат — захват ждёт
        отпускания (цикл с sleep(0.05)) и лишь потом пауза 0.25 с."""
        kb = FakeKeyboard(["f9", "ctrl+f9"], enter_held_polls=2)
        ms = FakeMsvcrt(confirm=b"yy")
        tm = FakeTime()
        self.install(kb, ms, tm)

        self.assertEqual(self.run_rebind(), 0)

        self.assertEqual(tm.slept[:2], [0.05, 0.05])  # два опроса удержания
        self.assertEqual(tm.slept.count(0.25), 2)
        self.assertEqual(kb.read_hotkey_calls, 2)
        self.assertEqual(self.saved_cfg["hotkey_raw"], "f9")
        self.assertEqual(self.saved_cfg["hotkey_clean"], "ctrl+f9")

    def test_esc_and_n_rebind_again(self):
        """Esc и N возвращают к повторному захвату той же команды."""
        kb = FakeKeyboard(["f9", "ctrl+f8", "f8", "ctrl+f9"])
        ms = FakeMsvcrt(confirm=b"\x1b" + b"n" + b"y" + b"y")
        tm = FakeTime()
        self.install(kb, ms, tm)

        self.assertEqual(self.run_rebind(), 0)

        self.assertEqual(kb.read_hotkey_calls, 4)
        self.assertEqual(self.saved_cfg["hotkey_raw"], "f8")
        self.assertEqual(self.saved_cfg["hotkey_clean"], "ctrl+f9")

    def test_enter_confirms_without_leak(self):
        """Enter тоже подтверждает; его байт съеден confirm-чтением,
        перед следующим захватом буфер вычищен."""
        kb = FakeKeyboard(["f9", "ctrl+f9"])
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
        self.assertEqual(self.saved_cfg["hotkey_clean"], "ctrl+f9")

    def test_special_key_prefix_skipped(self):
        """Двухбайтовые префиксы спецклавиш (стрелки, F-клавиши)
        не сбивают подтверждение."""
        kb = FakeKeyboard(["f9", "ctrl+f9"])
        ms = FakeMsvcrt(confirm=b"\xe0H" + b"y" + b"y")
        tm = FakeTime()
        self.install(kb, ms, tm)

        self.assertEqual(self.run_rebind(), 0)

        self.assertEqual(bytes(ms.confirm_read), b"\xe0Hyy")
        self.assertEqual(self.saved_cfg["hotkey_raw"], "f9")
        self.assertEqual(self.saved_cfg["hotkey_clean"], "ctrl+f9")


if __name__ == "__main__":
    unittest.main(verbosity=2)
