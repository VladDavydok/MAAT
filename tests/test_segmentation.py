"""Unit tests for Algorithm 1: Offset-Based Segmentation."""

import pytest

from src.segmentation import compute_last_token_indices, offset_based_segmentation


def test_paper_figure1_example():
    """Exact example from Figure 1 / Appendix K: 'CH4 — formula for methane'."""
    # Teacher: _C(0,2), H4(2,4), _—(4,6), _for(6,10), m(10,11), ula(11,14), _for(14,18), _met(18,22), hane(22,26)
    o_t = [(0, 2), (2, 4), (4, 6), (6, 10), (10, 11), (11, 14), (14, 18), (18, 22), (22, 26)]
    # Student: _CH(0,3), 4(3,4), _—(4,6), _formula(6,14), _for(14,18), _met(18,22), hane(22,26)
    o_s = [(0, 3), (3, 4), (4, 6), (6, 14), (14, 18), (18, 22), (22, 26)]

    s_t, s_s = offset_based_segmentation(o_t, o_s)

    # Segments:
    # 0: CH4 -> [0, 0] vs [0, 0]
    # 1: —   -> [1] vs [1]
    # 2: formula -> [2, 2, 2] vs [2]
    # 3: for -> [3] vs [3]
    # 4: _met -> [4] vs [4]   (minimal offset segmentation splits _met and hane!)
    # 5: hane -> [5] vs [5]
    assert s_t == [0, 0, 1, 2, 2, 2, 3, 4, 5]
    assert s_s == [0, 0, 1, 2, 3, 4, 5]

    num_seg = s_t[-1] + 1
    assert num_seg == 6
    assert compute_last_token_indices(s_t, num_seg) == [1, 2, 5, 6, 7, 8]
    assert compute_last_token_indices(s_s, num_seg) == [1, 2, 3, 4, 5, 6]


def test_appendix_b_midword_split():
    """Example from Appendix B: (_for, m, ula) vs (_form, ula) splits mid-word before 'ula'."""
    o_t = [(0, 4), (4, 5), (5, 8)]  # _for, m, ula
    o_s = [(0, 5), (5, 8)]          # _form, ula

    s_t, s_s = offset_based_segmentation(o_t, o_s)
    assert s_t == [0, 0, 1]
    assert s_s == [0, 1]


def test_overlapping_chain_single_segment():
    """Worst case: staggered overlapping tokens merge into one segment."""
    o_t = [(0, 2), (2, 4), (4, 6)]
    o_s = [(0, 3), (3, 6)]

    s_t, s_s = offset_based_segmentation(o_t, o_s)
    assert s_t == [0, 0, 0]
    assert s_s == [0, 0]


def test_identical_tokenizations():
    o = [(0, 3), (3, 7), (7, 10)]
    s_t, s_s = offset_based_segmentation(o, o)
    assert s_t == [0, 1, 2]
    assert s_s == [0, 1, 2]


def test_empty_input():
    assert offset_based_segmentation([], [(0, 2)]) == ([], [])
    assert offset_based_segmentation([(0, 2)], []) == ([], [])
