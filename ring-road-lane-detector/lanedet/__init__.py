"""Classical, auditable lane-marking detector for Ring-Road-style dashcam footage."""
from .pipeline import LaneDetector, DetectorConfig, FrameResult

__all__ = ["LaneDetector", "DetectorConfig", "FrameResult"]
