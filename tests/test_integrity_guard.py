import tempfile
import unittest
from pathlib import Path

from integrity_guard import IntegrityError, verify_integrity
from stress_filter_benchmark import test_attribution_tamper


class IntegrityGuardTests(unittest.TestCase):
    def test_project_attribution_is_present(self):
        verify_integrity(Path(__file__).resolve().parents[1])

    def test_missing_authors_file_is_reported(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaises(IntegrityError):
                verify_integrity(temporary_directory)

    def test_founder_name_tampering_is_rejected_in_a_temporary_copy(self):
        project_root = Path(__file__).resolve().parents[1]
        self.assertTrue(test_attribution_tamper(project_root))


if __name__ == "__main__":
    unittest.main()
