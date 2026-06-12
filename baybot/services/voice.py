from __future__ import annotations

import os
import subprocess
import threading
import time
import urllib.request
import wave
import zipfile
from collections.abc import Callable
from pathlib import Path

from baybot.config import VoiceConfig, WakeWordConfig


# ── Default Piper voice model URL (English, medium quality) ──────────────────

_PIPER_MODEL_URL = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
    "en/en_US/lessac/medium/en_US-lessac-medium.onnx"
)
_PIPER_CONFIG_URL = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
    "en/en_US/lessac/medium/en_US-lessac-medium.onnx.json"
)


class VoiceService:
    def __init__(self, config: VoiceConfig) -> None:
        self.config = config

    def record_to_wav(self, path: Path | None = None, *, seconds: int | None = None) -> Path:
        import numpy as np  # type: ignore
        import sounddevice as sd  # type: ignore

        target = path or Path("baybot-input.wav")
        duration = seconds or self.config.record_seconds
        audio = sd.rec(
            int(duration * self.config.sample_rate),
            samplerate=self.config.sample_rate,
            channels=1,
            dtype="int16",
        )
        sd.wait()
        target.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(target), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(self.config.sample_rate)
            handle.writeframes(audio.tobytes())
        return target

    def record_with_vad(self, path: Path | None = None, *, max_seconds: int = 30, silence_seconds: float = 2.0) -> Path:
        """Record audio with voice-activity detection — stops after silence_seconds of quiet."""
        import numpy as np  # type: ignore
        import sounddevice as sd  # type: ignore

        target = path or Path("baybot-input.wav")
        target.parent.mkdir(parents=True, exist_ok=True)
        sr = self.config.sample_rate
        block_size = int(sr * 0.1)  # 100ms blocks
        threshold = 500  # amplitude threshold for speech
        frames: list[bytes] = []
        silent_blocks = 0
        max_silent = int(silence_seconds / 0.1)

        def callback(indata, frame_count, time_info, status):
            nonlocal silent_blocks
            frames.append(indata.copy().tobytes())
            rms = int(np.sqrt(np.mean(indata.astype(np.float32) ** 2)))
            if rms < threshold:
                silent_blocks += 1
            else:
                silent_blocks = 0

        with sd.InputStream(samplerate=sr, channels=1, dtype="int16", blocksize=block_size, callback=callback):
            deadline = time.time() + max_seconds
            while time.time() < deadline:
                if silent_blocks >= max_silent and len(frames) > max_silent:
                    break
                time.sleep(0.05)

        with wave.open(str(target), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sr)
            handle.writeframes(b"".join(frames))
        return target

    def transcribe(self, wav_path: Path) -> str:
        from faster_whisper import WhisperModel  # type: ignore

        model = WhisperModel(self.config.stt_model, device="cpu", compute_type="int8")
        segments, _ = model.transcribe(str(wav_path))
        return " ".join(segment.text.strip() for segment in segments).strip()

    def listen_once(self) -> str:
        wav = self.record_to_wav(Path.home() / ".baybot" / "last-input.wav")
        return self.transcribe(wav)

    def listen_with_vad(self) -> str:
        """Listen with voice-activity detection — more natural than fixed duration."""
        wav = self.record_with_vad(Path.home() / ".baybot" / "last-input.wav")
        return self.transcribe(wav)

    def speak(self, text: str) -> Path:
        model_path = self.config.piper_voice_model
        if not model_path:
            model_path = self._ensure_piper_model()
        if not model_path:
            raise RuntimeError(
                "Set voice.piper_voice_model in ~/.baybot/config.yaml "
                "or install Piper and a voice model."
            )
        output = Path(self.config.output_wav)
        output.parent.mkdir(parents=True, exist_ok=True)

        # Try Piper executable first.
        piper_exe = self.config.piper_executable
        try:
            proc = subprocess.run(
                [piper_exe, "--model", model_path, "--output_file", str(output)],
                input=text,
                text=True,
                capture_output=True,
                timeout=60,
            )
            if proc.returncode == 0:
                self._play_wav(output)
                return output
        except FileNotFoundError:
            pass

        # Fallback: try piper-tts Python package.
        try:
            from piper import PiperVoice  # type: ignore

            voice = PiperVoice.load(model_path)
            with wave.open(str(output), "wb") as wav:
                voice.synthesize(text, wav)
            self._play_wav(output)
            return output
        except ImportError:
            pass

        raise RuntimeError(
            f"Neither piper executable ({piper_exe}) nor piper-tts Python package is available."
        )

    def _ensure_piper_model(self) -> str:
        """Auto-download a default Piper voice model if none is configured."""
        model_dir = Path.home() / ".baybot" / "models" / "piper"
        model_path = model_dir / "en_US-lessac-medium.onnx"
        config_path = model_dir / "en_US-lessac-medium.onnx.json"
        if model_path.exists() and config_path.exists():
            return str(model_path)
        model_dir.mkdir(parents=True, exist_ok=True)
        try:
            print("Downloading Piper voice model (one-time, ~60 MB)...")
            urllib.request.urlretrieve(_PIPER_MODEL_URL, str(model_path))
            urllib.request.urlretrieve(_PIPER_CONFIG_URL, str(config_path))
            print(f"Model saved to {model_path}")
            return str(model_path)
        except Exception:
            return ""

    def _play_wav(self, path: Path) -> None:
        try:
            import winsound

            winsound.PlaySound(str(path), winsound.SND_FILENAME)
        except Exception:
            try:
                import sounddevice as sd  # type: ignore
                import soundfile as sf  # type: ignore

                data, samplerate = sf.read(str(path))
                sd.play(data, samplerate)
                sd.wait()
            except Exception:
                return


class WakeWordListener:
    def __init__(self, config: WakeWordConfig) -> None:
        self.config = config
        self.running = False
        self.thread: threading.Thread | None = None
        self._callback: Callable[[], None] | None = None

    def on_detection(self, callback: Callable[[], None]) -> None:
        self._callback = callback

    def start(self) -> None:
        try:
            import openwakeword.model  # type: ignore  # noqa: F401
            import sounddevice  # type: ignore  # noqa: F401
        except Exception as exc:
            raise RuntimeError("openWakeWord is not installed or not configured.") from exc
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)

    def _loop(self) -> None:
        import numpy as np  # type: ignore
        import sounddevice as sd  # type: ignore
        from openwakeword.model import Model  # type: ignore

        model = Model(wakeword_models=[self.config.model] if self.config.model else None)
        sample_rate = 16000
        frame_size = 1280
        last_detection = 0.0

        def callback(indata, frames, time_info, status) -> None:  # type: ignore[no-untyped-def]
            nonlocal last_detection
            if not self.running:
                return
            audio = np.asarray(indata[:, 0] * 32767, dtype=np.int16)
            predictions = model.predict(audio)
            score = max(float(value) for value in predictions.values()) if predictions else 0.0
            if score >= self.config.threshold and time.time() - last_detection > 2:
                last_detection = time.time()
                if self._callback:
                    self._callback()

        with sd.InputStream(
            channels=1,
            samplerate=sample_rate,
            blocksize=frame_size,
            dtype="float32",
            callback=callback,
        ):
            while self.running:
                time.sleep(0.1)
