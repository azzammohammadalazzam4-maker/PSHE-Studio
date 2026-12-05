import time
import unittest
from unittest.mock import Mock

from stability_guardian import StabilityGuardian, StabilityLimitExceeded


class StabilityGuardianTests(unittest.TestCase):
    def test_memory_limit_runs_cleanup_then_aborts_if_pressure_remains(self):
        guardian = StabilityGuardian(0.5)
        guardian._pressure = Mock(side_effect=[
            (100, 91.0, False, True),
            (100, 91.0, False, True),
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


if __name__ == "__main__":
    unittest.main()
