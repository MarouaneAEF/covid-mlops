from covid_mlops.models.resnet import build_model 
import torch


def test_model_returns_two_scores():
    model = build_model()
    test_image = torch.zeros(1, 1, 299, 299)
    out = model(test_image)#

    assert out.shape == (1, 2)