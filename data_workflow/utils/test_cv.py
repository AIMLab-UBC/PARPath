import unittest

import numpy.testing

from data_workflow.utils.cv import get_histogram_threshold


class TestGetHistogramThreshold(unittest.TestCase):

    def test_validity(self):
        cases = [
            {
                'input': {
                    'histogram': [1, 2, 3, 3, 2, 1],
                    'bins': [-3, -2, -1, 0, 1, 2]
                },
                'output': -1
            },
            {
                'input': {
                    'histogram': [1, 2, 3, 10, 2, 1],
                    'bins': [-3, -2, -1, 0, 1, 2]
                },
                'output': -1
            },
            {
                'input': {
                    'histogram': [10, 3, 2, 1],
                    'bins': [-3, -2, -1, 0]
                },
                'output': -3
            },
            {
                'input': {
                    'histogram': [1, 2, 3, 2, 1],
                    'bins': [-2, -1, 0, 1, 2]
                },
                'output': 0
            },
            {
                'input': {
                    'histogram': [1, 2, 3, 2, 1],
                    'bins': [-1, 0, 1, 2, 3]
                },
                'output': 1
            }
        ]

        for case in cases:
            output = get_histogram_threshold(**case['input'])
            numpy.testing.assert_equal(output, case['output'])


if __name__ == '__main__':
    unittest.main()
