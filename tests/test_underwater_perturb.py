import torch

from remask.reliability import underwater_perturb


def test_underwater_perturb_batch_shapes_and_per_image_ambient():
    torch.manual_seed(0)
    images = torch.rand(4, 3, 32, 64)
    out = underwater_perturb(images, strength=0.35)
    assert out.shape == images.shape
    assert torch.all((out >= 0) & (out <= 1))
    # Each image gets its own ambient jitter, so equal inputs give different outputs.
    same = torch.full((2, 3, 32, 64), 0.5)
    torch.manual_seed(1)
    pair = underwater_perturb(same, strength=0.35)
    assert not torch.allclose(pair[0], pair[1])


def test_underwater_perturb_zero_strength_is_identity():
    images = torch.rand(2, 3, 16, 16)
    assert torch.equal(underwater_perturb(images, strength=0.0), images)
