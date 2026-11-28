"""Input/output of HDR videos and images.

Conventions: video frames are float64 arrays of shape (H, W, 3) holding linear BT.2020 RGB
values in absolute luminance (nits). Videos are HEVC-encoded with BT.2020 primaries, the PQ
transfer function, and 10-bit limited-range YCbCr.
"""

from .ffmpeg import VideoInfo, find_ffmpeg, probe_video
from .image import center_crop_to_aspect, read_hdr_image
from .video import HDRVideoReader, HDRVideoWriter, export_sdr_frame, read_hdr_video_frame, transcode_hdr_video

__all__ = [
    "HDRVideoReader",
    "HDRVideoWriter",
    "VideoInfo",
    "center_crop_to_aspect",
    "export_sdr_frame",
    "find_ffmpeg",
    "probe_video",
    "read_hdr_image",
    "read_hdr_video_frame",
    "transcode_hdr_video",
]
