"""Run after training with python -m unittest test_app."""
import runpy
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np


class AppTest(unittest.TestCase):
    def test_countries(self):
        for country in ("France", "Germany", "Spain"):
            with self.subTest(country=country):
                ui = MagicMock()
                ui.columns.return_value = (MagicMock(), MagicMock())
                ui.number_input.side_effect = [600, 50000, 50000]
                ui.slider.side_effect = [30, 3, 1]
                ui.selectbox.side_effect = [country, "Male", 1, 1]
                with patch.dict(sys.modules, streamlit=ui):
                    state = runpy.run_path("app.py")
                ui.error.assert_not_called()
                self.assertIn(country, state["countries"])
                encoded = state["model"][0].transform(state["input_data"])
                np.testing.assert_array_equal(
                    encoded[0, :3], state["countries"] == country
                )
