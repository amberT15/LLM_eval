from __future__ import annotations

import unittest

import numpy as np

from data_orientation import archived_channels_last


class ArchivedOrientationTests(unittest.TestCase):
    def test_transposes_channels_first_archive_once(self) -> None:
        source = np.arange(2 * 4 * 200).reshape(2, 4, 200)
        actual = archived_channels_last(source)
        self.assertEqual(actual.shape, (2, 200, 4))
        np.testing.assert_array_equal(actual[:, :, 0], source[:, 0, :])

    def test_rejects_already_transposed_input(self) -> None:
        with self.assertRaisesRegex(AssertionError, "rows, 4, 200"):
            archived_channels_last(np.zeros((2, 200, 4)))


if __name__ == "__main__":
    unittest.main()
