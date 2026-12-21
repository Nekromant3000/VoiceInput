#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Системный push-to-talk голосовой ввод для Windows.

Режимы:
  * hotkey_raw   — обычная диктовка: faster-whisper + словарь терминов;
  * hotkey_clean — диктовка + очистка слов-паразитов и оформление абзацев
                   через локальный LLM (Basalt / LM Studio / Strata).

Запуск:                    voice.bat  или  python voice.py
Переназначение клавиш:     rebind.bat или  python voice.py --rebind
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

try:
    import msvcrt
    import winsound

    import httpx
    import keyboard
    import numpy as np
    import pyperclip
    import sounddevice as sd
except ImportError as exc:
    print(f"[voice] Не хватает зависимостей: {exc}")
    print("[voice] Запусти voice.bat — он создаст .venv и установит всё необходимое.")
    sys.exit(1)

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
VOCAB_PATH = BASE_DIR / "vocabulary.txt"

SAMPLE_RATE = 16000
POLL_INTERVAL = 0.02      # опрос состояния клавиш в главном цикле
RECORD_POLL = 0.05        # опрос состояния клавиш во время записи
PASTE_DELAY = 0.05        # пауза между копированием и Ctrl+V

LLM_SERVER_TIMEOUT = 2.0   # таймаут поиска локального LLM-сервера
LLM_TIMEOUT = 120.0        # таймаут генерации ответа

DEFAULT_CONFIG = {
    "hotkey_raw": "f9",
    "hotkey_clean": "ctrl+f9",
    "whisper_model": "large-v3-turbo",
    "language": "ru",
    "gain": 1.6,
    "min_hold_sec": 0.35,
    "llm_base_urls": [
        "http://localhost:8080/v1",
        "http://localhost:1234/v1",
        "http://localhost:47831/v1",
    ],
}

_WHISPER_MODEL = None


# ---------------------------------------------------------------------------
# Конфигурация и словарь
# ---------------------------------------------------------------------------

def load_config() -> dict:
    """Читает config.json, дополняя отсутствующие поля значениями по умолчанию."""
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                cfg.update(data)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[voice] Предупреждение: не удалось прочитать config.json ({exc});"
                  " использую значения по умолчанию.")
    return cfg


def save_config(cfg: dict) -> None:
    with open(CONFIG_PATH, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def load_vocabulary() -> list:
    """Читает vocabulary.txt: по одному термину на строку, строки с '#' — комментарии."""
    if not VOCAB_PATH.exists():
        return []
    terms = []
    try:
        text = VOCAB_PATH.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"[voice] Не удалось прочитать vocabulary.txt: {exc}")
        return []
    for line in text.splitlines():
        term = line.strip()
        if term and not term.startswith("#"):
            terms.append(term)
    return terms


# ---------------------------------------------------------------------------
# Комбинации клавиш
# ---------------------------------------------------------------------------

def parse_combo(raw) -> list:
    """Разбирает строку комбинации в список клавиш.

    'ctrl+f9'  -> ['ctrl', 'f9']
    'right alt' -> ['right alt']   (пробел внутри имени клавиши сохраняется)
    """
    if isinstance(raw, (list, tuple)):
        parts = [str(p) for p in raw]
    else:
        parts = str(raw).split("+")
    keys = [p.strip().lower() for p in parts if p.strip()]
    if not keys:
        raise ValueError(f"Не удалось разобрать комбинацию клавиш: {raw!r}")
    return keys


def _is_key_down(key: str) -> bool:
    try:
        return bool(keyboard.is_pressed(key))
    except Exception:
        return False


def combo_pressed(keys: list) -> bool:
    """True только когда зажаты ВСЕ клавиши комбинации одновременно."""
    return all(_is_key_down(k) for k in keys)


def wait_combo_held(keys: list, min_hold: float) -> bool:
    """Ждёт, пока вся комбинация будет зажата, и удерживается не меньше min_hold
    секунд (защита от случайных коротких нажатий).

    True  — комбинацию можно запускать;
    False — пользователь отпустил клавиши раньше времени (молча игнорируем).
    """
    while not combo_pressed(keys):
        time.sleep(POLL_INTERVAL)
    deadline = time.time() + min_hold
    while time.time() < deadline:
        if not combo_pressed(keys):
            return False
        time.sleep(POLL_INTERVAL)
    return True


def wait_keys_released(keys: list, timeout: float = 1.5) -> None:
    """Небольшая пауза после записи: ждём полного отпускания клавиш,
    чтобы Ctrl+V не смешался с удерживаемой физически клавишей."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not any(_is_key_down(k) for k in keys):
            return
        time.sleep(0.02)


# ---------------------------------------------------------------------------
# Запись и распознавание
# ---------------------------------------------------------------------------

def record_until_release(keys: list) -> np.ndarray:
    """Пишет звук с микрофона, пока зажата хотя бы одна клавиша комбинации."""
    frames = []

    def callback(indata, nframes, time_info, status):
        if status:
            print(f"[voice] Звук: {status}", file=sys.stderr)
        frames.append(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                        dtype="int16", callback=callback):
        while combo_pressed(keys):
            time.sleep(RECORD_POLL)

    if not frames:
        return np.zeros((0, 1), dtype=np.int16)
    return np.concatenate(frames, axis=0)


def to_float32(audio: np.ndarray, gain: float) -> np.ndarray:
    """Приводит запись к float32 [-1, 1] с программным усилением громкости."""
    if audio.dtype == np.int16:
        data = audio.astype(np.float32) / 32768.0
    else:
        data = audio.astype(np.float32)
    if gain and gain != 1.0:
        data = data * gain
    return np.clip(data, -1.0, 1.0).reshape(-1)


def get_whisper(model_name: str):
    """Загружает faster-whisper: CUDA float16, при неудаче — CPU int8."""
    global _WHISPER_MODEL
    if _WHISPER_MODEL is not None:
        return _WHISPER_MODEL
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("[voice] faster-whisper не установлен."
              " Запусти voice.bat — он установит зависимости в .venv.")
        raise
    print(f"[voice] Загружаю модель «{model_name}» (CUDA, float16)..."
          " Первый запуск может качать модель из сети.")
    try:
        _WHISPER_MODEL = WhisperModel(model_name, device="cuda",
                                      compute_type="float16")
        print("[voice] Модель готова: CUDA float16.")
    except Exception as exc:
        print(f"[voice] CUDA недоступна ({exc}). Переключаюсь на CPU int8...")
        _WHISPER_MODEL = WhisperModel(model_name, device="cpu",
                                      compute_type="int8")
        print("[voice] Модель готова: CPU int8 (медленнее, но работает).")
    return _WHISPER_MODEL


def transcribe(audio: np.ndarray, cfg: dict, prompt: str) -> str:
    """Распознаёт речь; vocabulary.txt уходит в initial_prompt,
    чтобы сленг и термины распознавались корректно."""
    model = get_whisper(str(cfg.get("whisper_model", "large-v3-turbo")))
    segments, _info = model.transcribe(
        audio,
        language=str(cfg.get("language", "ru")),
        initial_prompt=prompt or None,
        vad_filter=True,
    )
    text = " ".join(segment.text.strip() for segment in segments)
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# Локальный LLM: очистка слов-паразитов
# ---------------------------------------------------------------------------

def find_llm_server(base_urls: list):
    """Возвращает (base_url, id_первой_модели) первого доступного сервера
    из llm_base_urls (Basalt / LM Studio / Strata), либо (None, None)."""
    for base in base_urls:
        url = str(base).rstrip("/") + "/models"
        try:
            resp = httpx.get(url, timeout=LLM_SERVER_TIMEOUT)
            if resp.status_code != 200:
                continue
            models = resp.json().get("data") or []
            for item in models:
                model_id = item.get("id")
                if model_id:
                    return str(base).rstrip("/"), str(model_id)
        except Exception:
            continue
    return None, None


def llm_request(text: str, base_url: str, model_id: str, vocab_terms: list) -> str:
    vocab = ", ".join(vocab_terms) if vocab_terms else "—"
    system = (
        "Ты — постобработчик расшифровки голосового ввода. Выполни три шага:\n"
        "1. Убери слова-паразиты и оговорки (ну, типа, короче, вот, э-э, эм"
        " и подобные им).\n"
        "2. Исправь явные ошибки распознавания и оформи текст абзацами, где уместно.\n"
        "3. СТРОГО без изменений сохрани все термины из словаря (в том написании,"
        " в котором они даны): " + vocab + ".\n"
        "Ничего не добавляй от себя. Верни только итоговый текст."
    )
    resp = httpx.post(
        base_url + "/chat/completions",
        json={
            "model": model_id,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": text},
            ],
            "temperature": 0.1,
            "stream": False,
        },
        timeout=LLM_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    return str(data["choices"][0]["message"]["content"]).strip()


def clean_with_llm(text: str, cfg: dict, vocab_terms: list):
    """Отправляет текст на первый доступный локальный сервер; при недоступности
    возвращает None (вставится исходная расшифровка)."""
    base_urls = cfg.get("llm_base_urls") or DEFAULT_CONFIG["llm_base_urls"]
    base_url, model_id = find_llm_server(base_urls)
    if not base_url:
        print("[voice] Локальный LLM-сервер не найден — вставляю текст без очистки.")
        return None
    print(f"[voice] Очистка через LLM: {model_id} @ {base_url} ...")
    try:
        cleaned = llm_request(text, base_url, model_id, vocab_terms)
        return cleaned or None
    except Exception as exc:
        print(f"[voice] LLM не ответил ({exc}) — вставляю текст без очистки.")
        return None


# ---------------------------------------------------------------------------
# Вставка текста и сессия диктовки
# ---------------------------------------------------------------------------

def paste_text(text: str) -> bool:
    pyperclip.copy(text)
    time.sleep(PASTE_DELAY)
    keyboard.send("ctrl+v")
    return True


def run_session(cfg: dict, keys: list, mode: str) -> None:
    """Одна диктовка: удержание -> запись -> распознавание -> (очистка) -> вставка."""
    # Словарь перечитываем каждую сессию: можно править vocabulary.txt на лету.
    vocab_terms = load_vocabulary()
    prompt = ", ".join(vocab_terms)

    min_hold = float(cfg.get("min_hold_sec", DEFAULT_CONFIG["min_hold_sec"]))
    if not wait_combo_held(keys, min_hold):
        return  # короткое случайное нажатие — игнорируем, без бипа и записи

    winsound.Beep(650, 70)  # старт записи
    title = "диктовка" if mode == "raw" else "диктовка + очистка LLM"
    print(f"[voice] Запись ({title})... говори, удерживая клавиши.")

    audio = record_until_release(keys)
    if audio.size == 0:
        print("[voice] Запись пустая — ничего не вставляю.")
        return

    print("[voice] Распознавание...")
    audio_f32 = to_float32(audio, float(cfg.get("gain", 1.0)))
    text = transcribe(audio_f32, cfg, prompt)
    if not text:
        print("[voice] Речь не распознана.")
        return

    if mode == "clean":
        text = clean_with_llm(text, cfg, vocab_terms) or text

    wait_keys_released(keys)
    winsound.Beep(900, 60)  # готовность вставки
    paste_text(text)
    preview = text if len(text) <= 90 else text[:90] + "..."
    print(f"[voice] Вставлено: {preview}")


# ---------------------------------------------------------------------------
# Главный цикл
# ---------------------------------------------------------------------------

def main_loop() -> int:
    cfg = load_config()
    try:
        keys_raw = parse_combo(cfg.get("hotkey_raw", DEFAULT_CONFIG["hotkey_raw"]))
        keys_clean = parse_combo(cfg.get("hotkey_clean", DEFAULT_CONFIG["hotkey_clean"]))
    except ValueError as exc:
        print(f"[voice] {exc}")
        print("[voice] Запусти rebind.bat, чтобы настроить клавиши заново.")
        return 1

    print("[voice] Голосовой ввод запущен (push-to-talk).")
    print(f"[voice] Диктовка:       {' + '.join(keys_raw)}")
    print(f"[voice] Диктовка + LLM: {' + '.join(keys_clean)}")
    print("[voice] Зажми клавиши, говори, отпусти — текст вставится в активное окно.")
    print("[voice] Остановка: Ctrl+C или закрытие этого окна.")

    while True:
        try:
            # Сначала проверяем более длинную комбинацию (clean),
            # чтобы F9 внутри Ctrl+F9 не запускал обычную диктовку.
            if combo_pressed(keys_clean):
                run_session(cfg, keys_clean, "clean")
            elif combo_pressed(keys_raw):
                run_session(cfg, keys_raw, "raw")
            else:
                time.sleep(POLL_INTERVAL)
        except KeyboardInterrupt:
            print("\n[voice] Остановлено пользователем.")
            return 0
        except Exception as exc:
            print(f"[voice] Ошибка: {exc}")
            time.sleep(0.5)


# ---------------------------------------------------------------------------
# Режим --rebind: настройка клавиш «как в Broforce»
# ---------------------------------------------------------------------------

# Клавиши, «хвост» нажатия которых критично погасить перед захватом:
# отпускание Enter или модификатора иначе мгновенно попадёт в read_hotkey().
_REBIND_GUARD_KEYS = ("enter", "alt", "alt gr", "ctrl", "shift")


def _flush_console_buffer() -> None:
    """Полностью вычитывает буфер ввода консоли (msvcrt.kbhit/getch),
    чтобы «хвосты» нажатий и символов не провалились в следующий захват."""
    while True:
        try:
            if not msvcrt.kbhit():
                return
            msvcrt.getch()
        except OSError:
            return


def _wait_capture_idle() -> None:
    """Гасит гонку нажатий перед КАЖДЫМ keyboard.read_hotkey():
    ждёт, пока все опасные клавиши (Enter, Alt, Alt Gr, Ctrl, Shift)
    будут физически отпущены, выдерживает паузу 0.25 с и очищает буфер
    консоли. Иначе событие отпускания Enter (или хвост буфера ввода)
    сразу провалится в следующий read_hotkey() и будет записано
    как клавиша (классика: hotkey_clean = 'enter')."""
    while any(_is_key_down(k) for k in _REBIND_GUARD_KEYS):
        time.sleep(0.05)
    time.sleep(0.25)
    _flush_console_buffer()


def _read_confirm_key() -> str:
    """Ждёт одного нажатия для подтверждения/отмены прямо из буфера консоли.

    Читает msvcrt.getch() БЕЗ эха: нажатие подтверждения не печатается
    в консоль и не оставляет байтов в буфере для следующего захвата.
    'y' — клавиша Y или Enter (безопасно: перед следующим захватом
    _wait_capture_idle() дождётся отпускания и вычистит буфер);
    'n' — клавиши N или Esc — переназначить заново."""
    while True:
        ch = msvcrt.getch()
        if ch in (b"\x00", b"\xe0"):  # префикс спецклавиш (стрелки, F-клавиши)
            msvcrt.getch()           # — отбрасываем второй байт
            continue
        if ch in (b"y", b"Y", b"\r", b"\n"):
            return "y"
        if ch in (b"n", b"N", b"\x1b"):
            return "n"


def rebind_mode() -> int:
    cfg = load_config()
    print("=" * 62)
    print(" Настройка горячих клавиш «как в Broforce»")
    print(" Для каждой команды нажми и отпусти клавишу или комбинацию")
    print(" (например, F9 или Ctrl+F9). Клавиши перехватываются на лету.")
    print(" Подтверждение — Y или Enter; переназначить заново — N или Esc.")
    print("=" * 62)
    print(f"Текущие значения: hotkey_raw = {cfg.get('hotkey_raw')!r},"
          f" hotkey_clean = {cfg.get('hotkey_clean')!r}")

    steps = (
        ("hotkey_raw", "обычную диктовку (Whisper + словарь)"),
        ("hotkey_clean", "диктовку с очисткой через локальный LLM"),
    )
    for field, title in steps:
        print(f"\nШаг: клавиша для {title}.")
        while True:
            # Перед КАЖДЫМ захватом гасим гонку: ждём полного отпускания
            # Enter/модификаторов и вычитываем буфер консоли — иначе хвост
            # предыдущего нажатия (в т.ч. Enter подтверждения) станет
            # «второй клавишей» следующего read_hotkey().
            _wait_capture_idle()
            print("Нажми и отпусти нужную клавишу или комбинацию...")
            try:
                hotkey = keyboard.read_hotkey(suppress=False)
            except Exception as exc:
                print(f"Не удалось перехватить клавиши: {exc}")
                return 1
            if not hotkey:
                print("Пустой ввод — попробуй ещё раз.")
                continue
            try:
                keys = parse_combo(hotkey)
            except ValueError:
                print(f"Не удалось разобрать комбинацию: {hotkey!r}."
                      " Попробуй ещё раз.")
                continue
            print(f"Распознано: {' + '.join(keys)}")
            print("Y или Enter — подтвердить, N или Esc — переназначить заново: ",
                  end="", flush=True)
            answer = _read_confirm_key()
            print()  # клавиша не эхоится — перевод строки рисуем сами
            if answer == "n":
                continue
            cfg[field] = "+".join(keys)
            break

    if parse_combo(cfg["hotkey_raw"]) == parse_combo(cfg["hotkey_clean"]):
        print("\nВнимание: обе команды назначены на одну комбинацию —"
              " срабатывать будет более длинная (clean).")

    save_config(cfg)
    print("\nСохранено в config.json:")
    print(f"  hotkey_raw   = {cfg['hotkey_raw']}")
    print(f"  hotkey_clean = {cfg['hotkey_clean']}")
    print("Перезапусти voice.bat, чтобы применить новые клавиши.")
    return 0


# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Системный push-to-talk голосовой ввод для Windows."
    )
    parser.add_argument(
        "--rebind",
        action="store_true",
        help="пошагово переназначить горячие клавиши и сохранить в config.json",
    )
    args = parser.parse_args(argv)
    if args.rebind:
        return rebind_mode()
    return main_loop()


if __name__ == "__main__":
    sys.exit(main())
