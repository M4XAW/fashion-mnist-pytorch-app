import pytest
import torch
from PIL import Image, ImageDraw

from fashion_mnist.inference import load_predictor, preprocess_image
from fashion_mnist.model import CLASS_NAMES, FashionCNN


def test_preprocessing_inverts_a_light_background():
    image = Image.new("RGB", (80, 120), "white")
    ImageDraw.Draw(image).rectangle((20, 20, 60, 100), fill="black")

    tensor, preview = preprocess_image(image)

    assert tensor.shape == (1, 28, 28)
    assert preview.mode == "L"
    assert preview.size == (28, 28)
    assert preview.getpixel((0, 0)) < preview.getpixel((14, 14))


def test_preprocessing_crops_large_product_photo_margins():
    image = Image.new("RGB", (200, 400), "white")
    ImageDraw.Draw(image).rectangle((65, 140, 135, 280), fill="black")

    _, preview = preprocess_image(image)
    bounding_box = preview.getbbox()

    assert bounding_box is not None
    assert bounding_box[2] - bounding_box[0] >= 10
    assert bounding_box[3] - bounding_box[1] >= 18


def test_preprocessing_composites_transparency_on_white():
    image = Image.new("RGBA", (100, 100), (255, 255, 255, 0))
    ImageDraw.Draw(image).ellipse((20, 20, 80, 80), fill=(0, 0, 0, 255))

    _, preview = preprocess_image(image)

    assert preview.getpixel((0, 0)) == 0
    assert preview.getpixel((14, 14)) > 200


def test_checkpoint_can_be_loaded_and_used(tmp_path):
    checkpoint_path = tmp_path / "model.pt"
    torch.save(
        {
            "model_state_dict": FashionCNN().state_dict(),
            "class_names": CLASS_NAMES,
            "mean": 0.286,
            "std": 0.353,
        },
        checkpoint_path,
    )
    predictor = load_predictor(checkpoint_path)

    predictions = predictor.predict(Image.new("L", (28, 28), 0))

    assert len(predictions) == len(CLASS_NAMES)
    assert sum(probability for _, probability in predictions) == pytest.approx(1.0)
    assert predictions == sorted(predictions, key=lambda item: item[1], reverse=True)
