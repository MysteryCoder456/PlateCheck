"""Client for the local C3 inference server."""

import base64
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class InferenceError(Exception):
    """A user-facing error from the local inference workflow."""


def analyze(photo: bytes) -> dict:
    url = os.getenv("PLATECHECK_API_URL", "http://127.0.0.1:8000").rstrip("/")
    payload = json.dumps({"image": base64.b64encode(photo).decode("ascii")}).encode()
    request = Request(
        f"{url}/calculate", data=payload, headers={"Content-Type": "application/json"}
    )
    try:
        with urlopen(request, timeout=120) as response:
            result = json.load(response)
    except HTTPError as exc:
        if exc.code in (413, 422):
            raise InferenceError(
                "The server could not accept this photo. Use a JPEG or PNG under 20 MiB and 50 MP."
            ) from exc
        raise InferenceError(
            f"The inference server returned HTTP {exc.code}. Check the server and retry."
        ) from exc
    except (URLError, OSError) as exc:
        raise InferenceError(
            "Could not reach the inference server or the request timed out. Check the server and retry."
        ) from exc
    except ValueError as exc:
        raise InferenceError(
            "The inference server returned an unreadable response."
        ) from exc

    if (
        not isinstance(result, dict)
        or not {"items", "total_mass_g", "catalog", "overlay_png"} <= result.keys()
    ):
        raise InferenceError(
            "This server does not provide the integrated PlateCheck response. Check the running version."
        )
    return result
