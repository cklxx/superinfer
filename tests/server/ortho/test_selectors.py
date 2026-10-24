from __future__ import annotations

import pytest

@pytest.mark.parametrize("capability,architecture", [((9, 0), "sm90"), ((10, 0), "sm100"), ((10, 3), "sm100")])
def test_gpu_detection_resolves_both_profiles(monkeypatch, capability, architecture):
    torch = pytest.importorskip("torch")
    from deepinfer.platform import PlatformGPU

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    monkeypatch.delenv("DEEPINFER_SM90_EXPERT_DTYPE", raising=False)
    platform = PlatformGPU()
    assert platform.profile.platform.name == platform.precision_profile.architecture == architecture
