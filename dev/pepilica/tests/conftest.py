import pytest
import torch


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(123)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
