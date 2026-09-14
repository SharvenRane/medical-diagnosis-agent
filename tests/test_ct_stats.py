import numpy as np

from clinical_agent.tools.ct import component_stats


def test_component_stats_counts_regions_and_measures_largest():
    mask = np.zeros((20, 20, 20), dtype=bool)
    mask[2:12, 2:5, 2:4] = True   # 10 voxels long
    mask[15:17, 15:17, 15:17] = True
    n, extent = component_stats(mask)
    assert n == 2 and extent == 15.0
    assert component_stats(np.zeros((4, 4, 4), dtype=bool)) == (0, 0.0)
