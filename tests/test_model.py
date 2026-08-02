import torch

from fashion_mnist.model import CLASS_NAMES, FashionCNN


def test_model_returns_one_logit_per_class():
    model = FashionCNN().eval()
    inputs = torch.randn(4, 1, 28, 28)

    with torch.inference_mode():
        output = model(inputs)

    assert output.shape == (4, len(CLASS_NAMES))
    assert torch.isfinite(output).all()

