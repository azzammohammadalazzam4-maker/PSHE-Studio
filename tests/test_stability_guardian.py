import time
import unittest
from unittest.mock import Mock, patch

from stability_guardian import StabilityGuardian, StabilityLimitExceeded


class StabilityGuardianTests(unittest.TestCase):
    def test_memory_limit_runs_cleanup_then_aborts_if_pressure_remains(self):
        guardian = StabilityGuardian(0.5)
        guardian._pressure = Mock(side_effect=[
            (100, 91.0, 150 * 1024**2, False, True),
            (100, 91.0, 150 * 1024**2, False, True),
        ])
        guardian._release_caches = Mock()

        with self.assertRaises(StabilityLimitExceeded):
            guardian.check_memory()

        guardian._release_caches.assert_called_once()

    def test_layer_watchdog_rejects_an_overdue_layer(self):
        guardian = StabilityGuardian(1.0, layer_timeout_seconds=0.01)
        guardian.check_memory = Mock()

        with self.assertRaisesRegex(TimeoutError, "Layer block"):
            guardian.end_layer("block", time.monotonic() - 1)

    def test_inference_continues_above_200_mib_available(self):
        guardian = StabilityGuardian(1.0)
        guardian.baseline_rss_bytes = 100
        guardian.process.memory_info = Mock(return_value=Mock(rss=100))
        guardian._release_caches = Mock()
        with patch("stability_guardian.psutil.virtual_memory") as memory:
            memory.return_value.percent = 95.0
            memory.return_value.available = 201 * 1024**2

            guardian.check_memory()

        guardian._release_caches.assert_not_called()

    def test_inference_stops_at_200_mib_available(self):
        guardian = StabilityGuardian(1.0)
        guardian.baseline_rss_bytes = 100
        guardian.process.memory_info = Mock(return_value=Mock(rss=100))
        with patch(
            "stability_guardian.psutil.virtual_memory",
            side_effect=[
                Mock(percent=95.0, available=200 * 1024**2),
                Mock(percent=95.0, available=200 * 1024**2),
            ],
        ):
            with self.assertRaisesRegex(StabilityLimitExceeded, "200 MiB available"):
                guardian.check_memory()

    def test_release_memory_returns_cleanup_status(self):
        guardian = StabilityGuardian(1.0)
        result = guardian.release_memory()
        self.assertTrue(result["gc_collect"])
        self.assertIn("working_set_trimmed", result)


if __name__ == "__main__":
    unittest.main()
