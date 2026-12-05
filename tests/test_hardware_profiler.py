import unittest

from hardware_profiler import recommended_mode


class HardwareProfilerTests(unittest.TestCase):
    def test_mode_boundaries_follow_available_ram(self):
        self.assertEqual(recommended_mode(3.99)[0], "ultra-low")
        self.assertEqual(recommended_mode(4.0)[0], "balanced")
        self.assertEqual(recommended_mode(16.0)[0], "balanced")
        self.assertEqual(recommended_mode(16.01)[0], "high-performance")


if __name__ == "__main__":
    unittest.main()
