import pandas as pd
import pytest

from pipeline.agreement import cohen_kappa


def test_cohen_kappa_known_value():
    # A: 18 yes / 18 no; B: 14 yes / 22 no; they agree on 14 yes and 18 no (32 of 36).
    a = pd.Series(["yes"] * 18 + ["no"] * 18)
    b = pd.Series(["yes"] * 14 + ["no"] * 4 + ["no"] * 18)
    assert round(cohen_kappa(a, b), 2) == 0.78


def test_one_shared_code_has_no_kappa():
    codes = pd.Series(["no"] * 5)
    assert cohen_kappa(codes, codes.copy()) is None


def test_mismatched_items_are_rejected():
    with pytest.raises(ValueError):
        cohen_kappa(pd.Series(["yes"], index=[1]), pd.Series(["yes"], index=[2]))
