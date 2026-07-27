"""Regression checks for the streaming-only employee chat UI."""

from __future__ import annotations

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class StreamingChatDefaultTests(unittest.TestCase):
    def test_chat_ui_is_streaming_only(self) -> None:
        app_script = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
        page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")

        self.assertIn("this.currentMode = 'stream';", app_script)
        self.assertIn("await this.sendStreamMessage(message);", app_script)
        self.assertNotIn("sendQuickMessage(", app_script)
        self.assertNotIn("modeSelectorBtn", page)
        self.assertNotIn('data-mode="quick"', page)


if __name__ == "__main__":
    unittest.main()
