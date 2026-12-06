from torch import nn


def predict_mass(image: bytes, model: nn.Module, mu: float, sd: float) -> float:
    """
    Predict the total food mass on the plate, in grams.

    image: raw PNG bytes (what `CalculateRequest.image` holds after base64 decoding).
    model: the C2 ResNet-18 with its 1-unit head, loaded from c2_best.pt, in eval mode.
    mu, sd: the "MU" and "SD" values stored in c2_best.pt, used to convert the
        model's standardized output back to grams (pred * sd + mu).
    """

    # TODO: plug in inference code
    return 0.0
