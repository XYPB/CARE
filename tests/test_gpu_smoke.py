import os

import pytest


@pytest.mark.gpu
@pytest.mark.skipif(not os.getenv("CARE_RUN_GPU_TESTS"), reason="requires local checkpoints and CARE_RUN_GPU_TESTS=1")
def test_gpu_artifact_gate():
    import torch

    assert torch.cuda.is_available()

