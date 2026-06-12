"""Baybot GUI overlay — always-on-top, semi-transparent, non-focus-stealing.

The overlay runs in its own daemon thread and communicates with the
Orchestrator through thread-safe queues.  All tkinter calls are dispatched
via ``widget.after()`` so they happen on the Tk event-loop thread rather than
the caller's thread.

Usage (minimal):
    overlay = BaybotOverlay(on_submit=my_callback)
    overlay.start()                  # launches Tk in a background thread
    overlay.set_status("listening")
    overlay.add_message("user", "Hello")
    overlay.add_message("assistant", "Hi there!")
    overlay.stop()
"""

from __future__ import annotations

import queue
import threading
from typing import Callable

# Status colours (background chip)
_STATUS_COLOURS: dict[str, str] = {
    "idle":      "#4a4a4a",
    "listening": "#1a6b3c",
    "thinking":  "#1a4a7a",
    "speaking":  "#7a3a1a",
    "error":     "#7a1a1a",
}

_BG_COLOUR       = "#1e1e1e"
_TEXT_COLOUR     = "#e0e0e0"
_DIM_COLOUR      = "#888888"
_INPUT_BG        = "#2d2d2d"
_INPUT_FG        = "#f0f0f0"
_HISTORY_BG      = "#262626"
_FONT_MAIN       = ("Segoe UI", 10)
_FONT_MONO       = ("Consolas", 9)
_FONT_STATUS     = ("Segoe UI", 9, "bold")
_WINDOW_WIDTH    = 420
_WINDOW_HEIGHT   = 340
_HISTORY_LINES   = 80        # maximum lines kept in the history widget
_UPDATE_INTERVAL = 50        # ms between queue-drain cycles


class BaybotOverlay:
    """Lightweight, always-on-top, semi-transparent Baybot overlay.

    Parameters
    ----------
    on_submit:
        Callable invoked (from the Tk thread) when the user presses Enter or
        clicks Send in the text input field.  Receives the typed string.
    initial_status:
        One of ``idle | listening | thinking | speaking | error``.
    """

    def __init__(
        self,
        on_submit: Callable[[str], None] | None = None,
        initial_status: str = "idle",
    ) -> None:
        self._on_submit = on_submit
        self._initial_status = initial_status

        # Thread-safe command queue: tuples of (method_name, *args)
        self._queue: queue.SimpleQueue[tuple] = queue.SimpleQueue()

        self._thread: threading.Thread | None = None
        self._root = None          # tk.Tk — set only on the Tk thread
        self._visible = True
        self._running = False

    # ── Public API (thread-safe, callable from any thread) ──────────────────

    def start(self) -> None:
        """Launch the overlay in a background daemon thread.

        Silently does nothing if a display / tkinter is unavailable.
        """
        if self._running:
            return
        self._thread = threading.Thread(
            target=self._run_tk,
            name="baybot-overlay",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Destroy the overlay window and stop the background thread."""
        self._queue.put(("_cmd_destroy",))

    def set_status(self, status: str) -> None:
        """Update the status indicator.  ``status`` must be one of the keys in
        ``_STATUS_COLOURS`` (idle / listening / thinking / speaking / error).
        """
        self._queue.put(("_cmd_set_status", status))

    def add_message(self, role: str, content: str) -> None:
        """Append a message to the history area.

        Parameters
        ----------
        role:
            ``"user"`` or ``"assistant"`` (anything else is shown as-is).
        content:
            The message text.
        """
        self._queue.put(("_cmd_add_message", role, content))

    def show(self) -> None:
        """Make the overlay visible."""
        self._queue.put(("_cmd_show",))

    def hide(self) -> None:
        """Hide the overlay (keeps the thread alive)."""
        self._queue.put(("_cmd_hide",))

    def toggle_visibility(self) -> None:
        """Toggle between visible and hidden."""
        self._queue.put(("_cmd_toggle",))

    # ── Tk thread ────────────────────────────────────────────────────────────

    def _run_tk(self) -> None:
        try:
            import tkinter as tk
            from tkinter import scrolledtext
        except Exception:
            return   # headless or tkinter not installed — silently no-op

        try:
            root = tk.Tk()
        except Exception:
            return   # no display available

        self._root = root
        self._running = True

        # ── Window chrome ────────────────────────────────────────────────────
        root.title("Baybot")
        root.overrideredirect(True)          # remove title bar / frame
        root.wm_attributes("-topmost", True) # always on top
        root.configure(bg=_BG_COLOUR)

        # Semi-transparency (works on Windows & most Linux compositors)
        try:
            root.wm_attributes("-alpha", 0.88)
        except tk.TclError:
            pass

        # Position top-right, leaving a small margin
        sw = root.winfo_screenwidth()
        root.geometry(f"{_WINDOW_WIDTH}x{_WINDOW_HEIGHT}+{sw - _WINDOW_WIDTH - 20}+40")

        # ── Status bar ───────────────────────────────────────────────────────
        status_frame = tk.Frame(root, bg=_BG_COLOUR)
        status_frame.pack(fill="x", padx=6, pady=(6, 2))

        self._status_chip = tk.Label(
            status_frame,
            text="  ● idle  ",
            bg=_STATUS_COLOURS["idle"],
            fg=_TEXT_COLOUR,
            font=_FONT_STATUS,
            padx=4,
            pady=2,
            relief="flat",
        )
        self._status_chip.pack(side="left")

        title_label = tk.Label(
            status_frame,
            text="Baybot",
            bg=_BG_COLOUR,
            fg=_DIM_COLOUR,
            font=_FONT_MAIN,
        )
        title_label.pack(side="left", padx=8)

        # Hide / show toggle button
        self._toggle_btn = tk.Button(
            status_frame,
            text="–",
            command=self._on_toggle_btn,
            bg=_BG_COLOUR,
            fg=_DIM_COLOUR,
            relief="flat",
            font=("Segoe UI", 11, "bold"),
            bd=0,
            padx=4,
        )
        self._toggle_btn.pack(side="right")

        # ── History (scrollable text widget) ─────────────────────────────────
        self._history = scrolledtext.ScrolledText(
            root,
            bg=_HISTORY_BG,
            fg=_TEXT_COLOUR,
            insertbackground=_TEXT_COLOUR,
            font=_FONT_MONO,
            wrap="word",
            state="disabled",
            relief="flat",
            bd=0,
            height=10,
        )
        self._history.pack(fill="both", expand=True, padx=6, pady=2)

        # Colour tags for message roles
        self._history.tag_config("user_label",      foreground="#6ec6ff", font=(*_FONT_MONO[:2], "bold"))
        self._history.tag_config("user_text",        foreground="#c8e6ff")
        self._history.tag_config("assistant_label", foreground="#a5d6a7", font=(*_FONT_MONO[:2], "bold"))
        self._history.tag_config("assistant_text",   foreground="#e0f2e9")
        self._history.tag_config("system_label",    foreground="#ffcc80", font=(*_FONT_MONO[:2], "bold"))
        self._history.tag_config("system_text",      foreground="#fff3e0")

        # ── Text input row ───────────────────────────────────────────────────
        input_frame = tk.Frame(root, bg=_BG_COLOUR)
        input_frame.pack(fill="x", padx=6, pady=(2, 6))

        self._input_var = tk.StringVar()
        self._input_entry = tk.Entry(
            input_frame,
            textvariable=self._input_var,
            bg=_INPUT_BG,
            fg=_INPUT_FG,
            insertbackground=_INPUT_FG,
            relief="flat",
            font=_FONT_MAIN,
            bd=4,
        )
        self._input_entry.pack(side="left", fill="x", expand=True, ipady=4)
        self._input_entry.bind("<Return>", self._on_enter)

        send_btn = tk.Button(
            input_frame,
            text="Send",
            command=self._on_send,
            bg="#1a6b3c",
            fg=_TEXT_COLOUR,
            activebackground="#2a8b4c",
            activeforeground=_TEXT_COLOUR,
            relief="flat",
            font=_FONT_MAIN,
            bd=0,
            padx=8,
            pady=4,
        )
        send_btn.pack(side="right", padx=(4, 0))

        # ── Window dragging support ───────────────────────────────────────────
        self._drag_x = 0
        self._drag_y = 0
        for widget in (status_frame, title_label):
            widget.bind("<ButtonPress-1>",   self._drag_start)
            widget.bind("<B1-Motion>",        self._drag_motion)

        # ── Keyboard shortcut Ctrl+Space → toggle ────────────────────────────
        root.bind_all("<Control-space>", lambda _e: self.toggle_visibility())

        # ── Apply initial status ─────────────────────────────────────────────
        self._apply_status(self._initial_status)

        # ── Periodic queue drain ─────────────────────────────────────────────
        root.after(_UPDATE_INTERVAL, self._drain_queue)

        # Start the Tk event loop (blocks until root is destroyed)
        root.mainloop()
        self._running = False

    # ── Command handlers (always called on the Tk thread via _drain_queue) ──

    def _drain_queue(self) -> None:
        """Called periodically on the Tk thread to process incoming commands."""
        try:
            while True:
                item = self._queue.get_nowait()
                cmd, *args = item
                handler = getattr(self, cmd, None)
                if handler:
                    handler(*args)
        except queue.Empty:
            pass
        finally:
            if self._root and self._running:
                self._root.after(_UPDATE_INTERVAL, self._drain_queue)

    def _cmd_set_status(self, status: str) -> None:
        colour = _STATUS_COLOURS.get(status, _STATUS_COLOURS["idle"])
        label = f"  ● {status}  "
        self._status_chip.config(text=label, bg=colour)

    def _cmd_add_message(self, role: str, content: str) -> None:
        widget = self._history
        widget.config(state="normal")
        if role == "user":
            widget.insert("end", "you  ", "user_label")
            widget.insert("end", content.strip() + "\n", "user_text")
        elif role == "assistant":
            widget.insert("end", "bot  ", "assistant_label")
            widget.insert("end", content.strip() + "\n", "assistant_text")
        else:
            widget.insert("end", f"{role}  ", "system_label")
            widget.insert("end", content.strip() + "\n", "system_text")

        # Trim old lines to keep memory bounded
        lines = int(widget.index("end-1c").split(".")[0])
        if lines > _HISTORY_LINES:
            widget.delete("1.0", f"{lines - _HISTORY_LINES}.0")

        widget.see("end")
        widget.config(state="disabled")

    def _cmd_show(self) -> None:
        if self._root:
            self._root.deiconify()
            self._visible = True
            self._toggle_btn.config(text="–")

    def _cmd_hide(self) -> None:
        if self._root:
            self._root.withdraw()
            self._visible = False
            self._toggle_btn.config(text="+")

    def _cmd_toggle(self) -> None:
        if self._visible:
            self._cmd_hide()
        else:
            self._cmd_show()

    def _cmd_destroy(self) -> None:
        self._running = False
        if self._root:
            self._root.destroy()
            self._root = None

    # ── Widget callbacks (run on the Tk thread) ──────────────────────────────

    def _on_toggle_btn(self) -> None:
        self._cmd_toggle()

    def _on_enter(self, _event=None) -> None:
        self._on_send()

    def _on_send(self) -> None:
        text = self._input_var.get().strip()
        if not text:
            return
        self._input_var.set("")
        self._cmd_add_message("user", text)
        if self._on_submit:
            try:
                self._on_submit(text)
            except Exception:
                pass  # caller's problem; don't crash the Tk thread

    def _apply_status(self, status: str) -> None:
        colour = _STATUS_COLOURS.get(status, _STATUS_COLOURS["idle"])
        self._status_chip.config(text=f"  ● {status}  ", bg=colour)

    # ── Drag support ─────────────────────────────────────────────────────────

    def _drag_start(self, event) -> None:
        self._drag_x = event.x_root
        self._drag_y = event.y_root

    def _drag_motion(self, event) -> None:
        if self._root is None:
            return
        dx = event.x_root - self._drag_x
        dy = event.y_root - self._drag_y
        self._drag_x = event.x_root
        self._drag_y = event.y_root
        x = self._root.winfo_x() + dx
        y = self._root.winfo_y() + dy
        self._root.geometry(f"+{x}+{y}")
