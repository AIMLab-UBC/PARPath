import unittest

import numpy as np
import numpy.testing

from data_workflow.histocartography_extension.nuclei_filter import NucleiFilter


class TestNucleiFilter(unittest.TestCase):

    @staticmethod
    def run_test(test_case):
        nuclei_filter = NucleiFilter(**test_case['param'])
        output = nuclei_filter.process(**test_case['input'])
        numpy.testing.assert_array_equal(output, test_case['output'])

    def test_smallest_area(self):
        cases = [
            {
                'input': {
                    'image': np.zeros((10, 10)),
                    'instance_map': np.array([
                        [0, 0, 0, 1, 1, 1, 0, 2, 0, 0],
                        [0, 0, 0, 1, 1, 0, 0, 2, 3, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 4, 4, 4, 4, 4, 0, 0, 0, 0],
                        [0, 5, 6, 7, 8, 0, 9, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 9, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 9, 0],
                        [0, 0, 10, 0, 0, 0, 0, 9, 9, 9],
                        [0, 10, 10, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    ])
                },
                'param': {
                    'smallest_area': 3
                },
                'output': np.array([
                    [0, 0, 0, 1, 1, 1, 0, 0, 0, 0],
                    [0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 4, 4, 4, 4, 4, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 9, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 9, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 9, 0],
                    [0, 0, 10, 0, 0, 0, 0, 9, 9, 9],
                    [0, 10, 10, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                ])
            }
        ]

        for case in cases:
            self.run_test(case)

    def test_largest_area(self):
        cases = [
            {
                'input': {
                    'image': np.zeros((10, 10)),
                    'instance_map': np.array([
                        [0, 0, 0, 1, 1, 1, 0, 2, 0, 0],
                        [0, 0, 0, 1, 1, 0, 0, 2, 3, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 4, 4, 4, 4, 4, 0, 0, 0, 0],
                        [0, 5, 6, 7, 8, 0, 9, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 9, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 9, 0],
                        [0, 0, 10, 0, 0, 0, 0, 9, 9, 9],
                        [0, 10, 10, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    ])
                },
                'param': {
                    'largest_area': 3
                },
                'output': np.array([
                    [0, 0, 0, 0, 0, 0, 0, 2, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 2, 3, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 5, 6, 7, 8, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 10, 0, 0, 0, 0, 0, 0, 0],
                    [0, 10, 10, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                ])
            }
        ]

        for case in cases:
            self.run_test(case)


if __name__ == '__main__':
    unittest.main()
