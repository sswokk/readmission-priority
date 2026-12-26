"""Exercise Streamlit offline without starting a server."""
from pathlib import Path
import unittest
from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def test_interactive_budget_does_not_change_fixed_result(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'), default_timeout=45).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "7,954")
        fixed = [m.value for m in app.metric[4:]]
        self.assertEqual(fixed[0], '1,980')
        app.slider[0].set_value(20).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "15,908")
        self.assertEqual(fixed, [m.value for m in app.metric[4:]])
        app.radio[0].set_value('Precision').run()
        self.assertFalse(app.exception)
