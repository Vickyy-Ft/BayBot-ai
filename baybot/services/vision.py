from __future__ import annotations

import base64
from pathlib import Path

from baybot.config import VisionConfig
from baybot.llm import OllamaClient


class VisionService:
    def __init__(self, config: VisionConfig, llm: OllamaClient) -> None:
        self.config = config
        self.llm = llm

    def capture_screen(self, filename: str = "screen.png") -> Path:
        target = Path(self.config.screenshot_dir)
        target.mkdir(parents=True, exist_ok=True)
        path = target / filename
        try:
            import mss  # type: ignore
            from PIL import Image  # type: ignore

            with mss.mss() as grabber:
                monitor = grabber.monitors[0]
                shot = grabber.grab(monitor)
                image = Image.frombytes("RGB", shot.size, shot.rgb)
                image.save(path)
                return path
        except Exception:
            from PIL import ImageGrab  # type: ignore

            ImageGrab.grab().save(path)
            return path

    def ocr(self, image_path: Path) -> str:
        if self.config.ocr_engine in {"auto", "tesseract"}:
            try:
                import pytesseract  # type: ignore
                from PIL import Image  # type: ignore

                return str(pytesseract.image_to_string(Image.open(image_path))).strip()
            except Exception:
                if self.config.ocr_engine == "tesseract":
                    raise
        try:
            import easyocr  # type: ignore

            reader = easyocr.Reader(["en"], gpu=False)
            parts = reader.readtext(str(image_path), detail=0)
            return "\n".join(str(part) for part in parts).strip()
        except Exception as exc:
            raise RuntimeError("No OCR engine is available. Install pytesseract or easyocr.") from exc

    def analyse(self, image_path: Path, question: str) -> str:
        data = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return self.llm.chat_with_images(
            question or "Describe the visible screen.",
            [data],
            model=self.llm.config.vision_model,
        )
