"""Independent C110 photo capture and optional detection operations.

Importing this module never connects to either the camera or detection service.
"""
from pathlib import Path
import sys


def capture_photo(path, camera_folder, timeout=20):
    """Capture one fresh frame and save it; never call a detection service."""
    import cv2

    folder = str(Path(camera_folder).resolve())
    if folder not in sys.path:
        sys.path.insert(0, folder)
    from camera_frame_capture import C110FrameCapture

    camera = C110FrameCapture()
    try:
        frames = camera.capture_frames(count=1, timeout=timeout)
    except Exception as error:
        raise RuntimeError(_capture_failure_advice(camera.rtsp_url, error)) from error
    if len(frames) != 1:
        raise RuntimeError("Camera did not return exactly one frame")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), frames[0]):
        raise OSError(f"Could not save captured frame to {path}")
    return path


def _capture_failure_advice(rtsp_url, error):
    """Say in plain words what to do when the C110 sent no frame.
    The C110 often stays off the network after its Wi-Fi drops (e.g. the PC hosting
    the hotspot restarted) until it is power-cycled."""
    import socket
    from urllib.parse import urlsplit

    url = urlsplit(rtsp_url)
    host, port = url.hostname, url.port or 554
    try:
        with socket.create_connection((host, port), timeout=3):
            on_network = True
    except OSError:
        on_network = False
    fix = ("Unplug the C110 camera, wait 10 s, plug it back in, wait about a minute, "
           "then recheck.")
    if not on_network:
        return (f"The deck camera (C110, {host}) is not on the network. {fix} "
                f"If it still fails, check the PC's Mobile hotspot is on.")
    return f"The deck camera (C110, {host}) is on the network but sent no picture ({error}). {fix}"


def detect_photo(path, detection_url, timeout=60):
    """Explicitly submit an already saved photo and return its positions mapping."""
    import requests

    path = Path(path)
    with path.open("rb") as stream:
        response = requests.post(
            detection_url, files={"image": (path.name, stream, "image/jpeg")},
            timeout=timeout,
        )
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict) or not isinstance(data.get("positions"), dict):
        raise ValueError("Detection response has no positions mapping")
    return data["positions"]
