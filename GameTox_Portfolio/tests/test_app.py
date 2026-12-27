"""Run Streamlit without a browser or access to private data."""
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


class ScannerTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertFalse(self.app.exception)

    def verdict(self):
        self.assertFalse(self.app.exception)
        return next((m.value for m in self.app.markdown if 'role="status"' in m.value), "")

    def test_example_then_switch_then_edit(self):
        app = self.app
        self.assertEqual(len(app.selectbox[0].options), 3)
        app.button[0].click().run()
        self.assertEqual(app.text_area[0].value, "12fc3k")
        for model in app.selectbox[0].options:
            app.selectbox[0].select(model).run()
            self.assertIn(">TOXIC<", self.verdict())
            self.assertIn(">fuck<", self.verdict())
            self.assertIn(model, self.verdict())
        app.text_area[0].set_value("gg 3v3").run()
        self.assertEqual(self.verdict(), "")
        app.button[-1].click().run()
        self.assertIn(">NON-TOXIC<", self.verdict())

    def test_blank_and_escaped_message(self):
        app = self.app
        app.button[-1].click().run()
        self.assertTrue(app.warning)
        app.text_area[0].set_value("12fc3k <em>test</em>").run()
        app.button[-1].click().run()
        self.assertIn("&lt;em&gt;", self.verdict())
        self.assertNotIn("<em>", self.verdict())
