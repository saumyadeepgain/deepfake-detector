"""Small, dependency-free UI helpers. No image data or inference."""

from threading import RLock

# Imported once per process; serialize hooks and inference on cached model.
INFERENCE_LOCK = RLock()

def gallery_bounds(count: int) -> tuple[int, int, int] | None:
    """Return inclusive minimum, maximum and default; None means no matches."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("Gallery count must be a nonnegative integer")
    if count == 0:
        return None
    high = min(count, 20)
    return 1, high, min(8, high)
