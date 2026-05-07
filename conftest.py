import pytest

# Override the model path fixture from tests/conftest.py to use the
# HuggingFace Hub ID since the cluster path /data/a5-alignment/... is unavailable.
@pytest.fixture
def model_id():
    return "Qwen/Qwen2.5-Math-1.5B"
