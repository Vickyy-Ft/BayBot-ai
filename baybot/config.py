from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .paths import BaybotPaths, expand_path


# ─── Validation helpers ────────────────────────────────────────────────────────

class ConfigValidationError(ValueError):
    """Raised when a loaded config value fails a basic sanity check."""


def _require_positive(value: float, name: str) -> None:
    if value <= 0:
        raise ConfigValidationError(f"{name} must be > 0, got {value!r}")


def _require_non_negative(value: float, name: str) -> None:
    if value < 0:
        raise ConfigValidationError(f"{name} must be >= 0, got {value!r}")


def _require_fraction(value: float, name: str) -> None:
    if not 0.0 <= value <= 1.0:
        raise ConfigValidationError(f"{name} must be between 0.0 and 1.0, got {value!r}")


def _require_non_empty_str(value: str, name: str) -> None:
    if not value or not value.strip():
        raise ConfigValidationError(f"{name} must not be empty")


# ─── Config dataclasses ────────────────────────────────────────────────────────


@dataclass
class LLMConfig:
    model: str = "llama3.1:8b"
    vision_model: str = "llava:13b"
    base_url: str = "http://localhost:11434"
    timeout_s: float = 30.0

    def __post_init__(self) -> None:
        _require_non_empty_str(self.model, "llm.model")
        _require_positive(self.timeout_s, "llm.timeout_s")
        if not self.base_url.startswith(("http://", "https://")):
            raise ConfigValidationError(
                f"llm.base_url must start with http:// or https://, got {self.base_url!r}"
            )


@dataclass
class MemoryConfig:
    chroma_path: str = "~/.baybot/db/chroma"
    faiss_path: str = "~/.baybot/db/faiss"
    backend: str = "sqlite"
    use_mem0: bool = False
    recency_boost_days: int = 7
    top_k: int = 5

    def __post_init__(self) -> None:
        _VALID_BACKENDS = {"sqlite", "chroma", "faiss"}
        if self.backend.lower() not in _VALID_BACKENDS:
            raise ConfigValidationError(
                f"memory.backend must be one of {sorted(_VALID_BACKENDS)}, got {self.backend!r}"
            )
        _require_positive(self.top_k, "memory.top_k")
        _require_non_negative(self.recency_boost_days, "memory.recency_boost_days")


@dataclass
class FinanceConfig:
    db_path: str = "~/.baybot/db/finance.db"
    monthly_budget: float | None = None

    def __post_init__(self) -> None:
        if self.monthly_budget is not None:
            _require_positive(self.monthly_budget, "finance.monthly_budget")


@dataclass
class ScheduleConfig:
    morning_briefing: str = "07:00"
    evening_summary: str = "18:00"
    health_check_seconds: int = 300
    calendar_poll_interval_min: int = 5

    def __post_init__(self) -> None:
        import re as _re
        _TIME_RE = _re.compile(r"^\d{1,2}:\d{2}$")
        for field_name, value in [
            ("schedule.morning_briefing", self.morning_briefing),
            ("schedule.evening_summary", self.evening_summary),
        ]:
            if not _TIME_RE.match(value):
                raise ConfigValidationError(
                    f"{field_name} must be in HH:MM format, got {value!r}"
                )
        _require_positive(self.health_check_seconds, "schedule.health_check_seconds")
        _require_positive(self.calendar_poll_interval_min, "schedule.calendar_poll_interval_min")


@dataclass
class VoiceConfig:
    stt_model: str = "base.en"
    record_seconds: int = 8
    sample_rate: int = 16000
    piper_executable: str = "piper"
    piper_voice_model: str = ""
    output_wav: str = "~/.baybot/tts-output.wav"


@dataclass
class WakeWordConfig:
    enabled: bool = False
    model: str = "hey_baybot"
    threshold: float = 0.6

    def __post_init__(self) -> None:
        _require_fraction(self.threshold, "wake_word.threshold")


@dataclass
class VisionConfig:
    screenshot_dir: str = "~/Pictures/Baybot"
    ocr_engine: str = "auto"


@dataclass
class NotificationsConfig:
    enabled: bool = True
    calendar_lead_time_min: int = 10


@dataclass
class GesturesConfig:
    enabled: bool = False
    open_palm: str = "wake_word"
    closed_fist: str = "cancel"
    two_fingers: str = "next"


@dataclass
class GoogleConfig:
    client_secret_file: str = "~/.baybot/credentials/google_client_secret.json"
    gmail_token_name: str = "gmail_token"
    calendar_token_name: str = "calendar_token"
    drive_token_name: str = "drive_token"


@dataclass
class HomeAssistantConfig:
    url: str | None = None
    token_name: str = "home_assistant_token"


@dataclass
class AutomationConfig:
    workflows_db: str = "~/.baybot/db/workflows.sqlite"
    downloads_dir: str = "~/Downloads"


@dataclass
class PassiveConfig:
    enabled: bool = True
    observations_db: str = "~/.baybot/db/observations.sqlite"


@dataclass
class StudyModeConfig:
    pomodoro_work_min: int = 25
    pomodoro_break_min: int = 5
    distraction_apps: list[str] = field(default_factory=list)
    study_materials: list[str] = field(default_factory=list)


@dataclass
class PrivacyConfig:
    mode: bool = False


@dataclass
class LoggingConfig:
    retention_days: int = 30
    log_routing_decisions: bool = True
    track_accuracy: bool = True


@dataclass
class SemanticRoutingConfig:
    enabled: bool = True
    confidence_threshold: float = 0.60
    timeout_seconds: float = 2.0
    fallback_to_keywords: bool = True
    hybrid_enabled: bool = True
    direct_threshold: float = 0.78
    arbitration_margin: float = 0.08

    def __post_init__(self) -> None:
        _require_fraction(self.confidence_threshold, "routing.semantic.confidence_threshold")
        _require_fraction(self.direct_threshold, "routing.semantic.direct_threshold")
        _require_fraction(self.arbitration_margin, "routing.semantic.arbitration_margin")
        _require_positive(self.timeout_seconds, "routing.semantic.timeout_seconds")
        if self.direct_threshold < self.confidence_threshold:
            raise ConfigValidationError(
                "routing.semantic.direct_threshold must be >= confidence_threshold "
                f"({self.direct_threshold} < {self.confidence_threshold})"
            )


@dataclass
class IntentExtractionConfig:
    enabled: bool = True
    model: str = "llama3.1:8b"


@dataclass
class RoutingConfig:
    """Configuration for semantic routing system."""
    semantic: SemanticRoutingConfig | dict[str, Any] = field(default_factory=SemanticRoutingConfig)
    intent_extraction: IntentExtractionConfig | dict[str, Any] = field(default_factory=IntentExtractionConfig)
    similarity_threshold: float = 0.42
    margin_threshold: float = 0.05
    top_k_candidates: int = 3
    enable_keyword_boost: bool = True
    cache_embeddings: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.semantic, dict):
            allowed = SemanticRoutingConfig.__dataclass_fields__.keys()
            self.semantic = SemanticRoutingConfig(
                **{key: value for key, value in self.semantic.items() if key in allowed}
            )
        if isinstance(self.intent_extraction, dict):
            allowed = IntentExtractionConfig.__dataclass_fields__.keys()
            self.intent_extraction = IntentExtractionConfig(
                **{key: value for key, value in self.intent_extraction.items() if key in allowed}
            )


@dataclass
class GuiConfig:
    enabled: bool = False
    width: int = 420
    height: int = 340
    opacity: float = 0.88

    def __post_init__(self) -> None:
        _require_positive(self.width, "gui.width")
        _require_positive(self.height, "gui.height")
        _require_fraction(self.opacity, "gui.opacity")


@dataclass
class BaybotConfig:
    owner_name: str = "Owner"
    llm: LLMConfig = field(default_factory=LLMConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    finance: FinanceConfig = field(default_factory=FinanceConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    wake_word: WakeWordConfig = field(default_factory=WakeWordConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    notifications: NotificationsConfig = field(default_factory=NotificationsConfig)
    google: GoogleConfig = field(default_factory=GoogleConfig)
    home_assistant: HomeAssistantConfig = field(default_factory=HomeAssistantConfig)
    automation: AutomationConfig = field(default_factory=AutomationConfig)
    passive: PassiveConfig = field(default_factory=PassiveConfig)
    study_mode: StudyModeConfig = field(default_factory=StudyModeConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    gestures: GesturesConfig = field(default_factory=GesturesConfig)
    gui: GuiConfig = field(default_factory=GuiConfig)


DEFAULT_CONFIG_TEXT = """# Baybot local configuration
owner_name: Owner

llm:
  model: llama3.1:8b
  vision_model: llava:13b
  base_url: http://localhost:11434
  timeout_s: 30

memory:
  backend: sqlite
  use_mem0: false
  chroma_path: ~/.baybot/db/chroma
  faiss_path: ~/.baybot/db/faiss
  recency_boost_days: 7
  top_k: 5

finance:
  db_path: ~/.baybot/db/finance.db
  monthly_budget: null

schedule:
  morning_briefing: "07:00"
  evening_summary: "18:00"
  health_check_seconds: 300
  calendar_poll_interval_min: 5

voice:
  stt_model: base.en
  record_seconds: 8
  sample_rate: 16000
  piper_executable: piper
  piper_voice_model: ""
  output_wav: ~/.baybot/tts-output.wav

wake_word:
  enabled: false
  model: hey_baybot
  threshold: 0.6

vision:
  screenshot_dir: ~/Pictures/Baybot
  ocr_engine: auto

notifications:
  enabled: true
  calendar_lead_time_min: 10

google:
  client_secret_file: ~/.baybot/credentials/google_client_secret.json
  gmail_token_name: gmail_token
  calendar_token_name: calendar_token
  drive_token_name: drive_token

gestures:
  enabled: false
  open_palm: "wake_word"
  closed_fist: "cancel"
  two_fingers: "next"

home_assistant:
  url: null
  token_name: home_assistant_token

automation:
  workflows_db: ~/.baybot/db/workflows.sqlite
  downloads_dir: ~/Downloads

passive:
  enabled: true
  observations_db: ~/.baybot/db/observations.sqlite

study_mode:
  pomodoro_work_min: 25
  pomodoro_break_min: 5
  distraction_apps: []
  study_materials: []

privacy:
  mode: false

logging:
  retention_days: 30
  log_routing_decisions: true
  track_accuracy: true

routing:
  semantic:
    enabled: true
    confidence_threshold: 0.60
    timeout_seconds: 2.0
    fallback_to_keywords: true
    hybrid_enabled: true
    direct_threshold: 0.78
    arbitration_margin: 0.08
  intent_extraction:
    enabled: true
    model: llama3.1:8b

gui:
  enabled: false
  width: 420
  height: 340
  opacity: 0.88
"""


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if value in {"null", "None", "~"}:
        return None
    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False
    if value.startswith('"') and value.endswith('"'):
        return value[1:-1]
    if value.startswith("'") and value.endswith("'"):
        return value[1:-1]
    if value == "[]":
        return []
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def _minimal_yaml_load(text: str) -> dict[str, Any]:
    """Small YAML subset parser used when PyYAML is not installed."""

    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if ":" not in raw:
            continue
        key, value = raw.strip().split(":", 1)
        while stack and indent <= stack[-1][0]:
            stack.pop()
        current = stack[-1][1]
        if value.strip() == "":
            nested: dict[str, Any] = {}
            current[key] = nested
            stack.append((indent, nested))
        else:
            current[key] = _parse_scalar(value)
    return root


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return data if isinstance(data, dict) else {}
    except ModuleNotFoundError:
        return _minimal_yaml_load(path.read_text(encoding="utf-8"))


def _section(section_type: type, data: dict[str, Any]) -> Any:
    allowed = section_type.__dataclass_fields__.keys()
    values = {key: value for key, value in data.items() if key in allowed}
    return section_type(**values)


def _baybot_home_path(paths: BaybotPaths, value: str | Path) -> str:
    raw = str(value)
    normalized = raw.replace("\\", "/")
    marker = "~/.baybot/"
    if normalized.startswith(marker):
        return str(paths.home / normalized[len(marker) :])
    return str(expand_path(raw))


def ensure_default_config(paths: BaybotPaths) -> None:
    if not paths.config.exists():
        paths.config.parent.mkdir(parents=True, exist_ok=True)
        paths.config.write_text(DEFAULT_CONFIG_TEXT, encoding="utf-8")


def load_config(paths: BaybotPaths) -> BaybotConfig:
    ensure_default_config(paths)
    raw = _load_yaml(paths.config)
    try:
        cfg = BaybotConfig(
            owner_name=str(raw.get("owner_name", "Owner")),
            llm=_section(LLMConfig, raw.get("llm", {}) or {}),
            memory=_section(MemoryConfig, raw.get("memory", {}) or {}),
            finance=_section(FinanceConfig, raw.get("finance", {}) or {}),
            schedule=_section(ScheduleConfig, raw.get("schedule", {}) or {}),
            voice=_section(VoiceConfig, raw.get("voice", {}) or {}),
            wake_word=_section(WakeWordConfig, raw.get("wake_word", {}) or {}),
            vision=_section(VisionConfig, raw.get("vision", {}) or {}),
            notifications=_section(NotificationsConfig, raw.get("notifications", {}) or {}),
            google=_section(GoogleConfig, raw.get("google", {}) or {}),
            home_assistant=_section(HomeAssistantConfig, raw.get("home_assistant", {}) or {}),
            automation=_section(AutomationConfig, raw.get("automation", {}) or {}),
            passive=_section(PassiveConfig, raw.get("passive", {}) or {}),
            study_mode=_section(StudyModeConfig, raw.get("study_mode", {}) or {}),
            privacy=_section(PrivacyConfig, raw.get("privacy", {}) or {}),
            logging=_section(LoggingConfig, raw.get("logging", {}) or {}),
            routing=_section(RoutingConfig, raw.get("routing", {}) or {}),
            gestures=_section(GesturesConfig, raw.get("gestures", {}) or {}),
            gui=_section(GuiConfig, raw.get("gui", {}) or {}),
        )
    except ConfigValidationError:
        raise  # Already descriptive — propagate as-is.
    except (TypeError, ValueError) as exc:
        raise ConfigValidationError(
            f"Config file at {paths.config} contains an invalid value: {exc}"
        ) from exc
    cfg.memory.chroma_path = _baybot_home_path(paths, cfg.memory.chroma_path)
    cfg.memory.faiss_path = _baybot_home_path(paths, cfg.memory.faiss_path)
    cfg.finance.db_path = _baybot_home_path(paths, cfg.finance.db_path)
    cfg.voice.output_wav = _baybot_home_path(paths, cfg.voice.output_wav)
    cfg.vision.screenshot_dir = str(expand_path(cfg.vision.screenshot_dir))
    cfg.google.client_secret_file = _baybot_home_path(paths, cfg.google.client_secret_file)
    cfg.automation.workflows_db = _baybot_home_path(paths, cfg.automation.workflows_db)
    cfg.automation.downloads_dir = str(expand_path(cfg.automation.downloads_dir))
    cfg.passive.observations_db = _baybot_home_path(paths, cfg.passive.observations_db)
    return cfg
