from __future__ import annotations

import unittest
from unittest.mock import patch

import launch_app


class LaunchAppReadinessTests(unittest.TestCase):
    def test_backend_project_ready_requires_ready_true(self) -> None:
        with patch("launch_app.read_json_url", return_value={"ready": True}):
            self.assertTrue(launch_app.backend_project_ready())

    def test_backend_project_ready_rejects_ready_false(self) -> None:
        with patch("launch_app.read_json_url", return_value={"ready": False, "checks": {"db": False}}):
            self.assertFalse(launch_app.backend_project_ready())

    def test_backend_project_ready_rejects_missing_json(self) -> None:
        with patch("launch_app.read_json_url", return_value=None):
            self.assertFalse(launch_app.backend_project_ready())

    def test_parse_backend_listener_pids_from_netstat(self) -> None:
        output = """
  Proto  Local Address          Foreign Address        State           PID
  TCP    127.0.0.1:8000         0.0.0.0:0              LISTENING       1234
  TCP    0.0.0.0:8000           0.0.0.0:0              LISTENING       5678
  TCP    127.0.0.1:5173         0.0.0.0:0              LISTENING       9999
  TCP    127.0.0.1:8000         127.0.0.1:54122        ESTABLISHED     1234
"""

        self.assertEqual(launch_app.parse_backend_listener_pids(output, port=8000), [1234, 5678])

    def test_parse_backend_listener_pids_accepts_ipv6(self) -> None:
        output = """
  TCP    [::]:8000              [::]:0                 LISTENING       4321
"""

        self.assertEqual(launch_app.parse_backend_listener_pids(output, port=8000), [4321])


if __name__ == "__main__":
    unittest.main()
