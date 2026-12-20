import torch

from src.models.cnn import ECG1DCNN
from src.models.lstm import ECG_LSTM


def test_model_input_and_output_dimensions():
    x = torch.randn(4, 216)
    cnn = ECG1DCNN(216, 5)
    lstm = ECG_LSTM(216, 5)
    assert cnn(x).shape == (4, 5)
    assert lstm(x).shape == (4, 5)
