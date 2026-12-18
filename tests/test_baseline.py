import numpy as np
import pytest

from main import mse


def test_hand_calculated_mse():
    assert mse(np.array([4.0, 4.0]), np.array([9.0, 11.0])) == 37.0


def test_rejects_accidental_broadcast():
    with pytest.raises(ValueError, match="same shape"):
        mse(np.array([[4.0], [4.0]]), np.array([9.0, 11.0]))


def test_rejects_empty_data():
    with pytest.raises(ValueError, match="at least one"):
        mse(np.array([]), np.array([]))
