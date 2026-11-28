"""Locating the ffmpeg/ffprobe executables and probing video metadata."""

import functools
import json
import shutil
import subprocess as sp
from dataclasses import dataclass
from pathlib import Path


@functools.cache
def find_ffmpeg() -> tuple[str, str]:
    """Return the paths to the ``ffmpeg`` and ``ffprobe`` executables on ``PATH``.

    ffmpeg must be built with the ``zscale`` filter (libzimg), which is used for all
    color-space, transfer-function, and range conversions. The result is cached.

    Returns:
        Paths to ``ffmpeg`` and ``ffprobe``.

    Raises:
        FileNotFoundError: If either executable is missing or ffmpeg lacks ``zscale``.
    """
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg not found in PATH.")
    if not ffprobe:
        raise FileNotFoundError("ffprobe not found in PATH.")

    filters = sp.run([ffmpeg, "-hide_banner", "-filters"], check=True, capture_output=True, text=True).stdout
    if " zscale " not in filters:
        raise FileNotFoundError("ffmpeg was built without the zscale filter (libzimg).")

    return ffmpeg, ffprobe


@dataclass(frozen=True)
class VideoInfo:
    """Basic metadata of the first video stream of a file."""

    width: int
    height: int
    frame_rate: float  # frames per second
    num_frames: int
    pixel_format: str  # ffmpeg pixel format, e.g., 'yuv444p10le'

    def __str__(self) -> str:
        resolution = f"{self.width:d}x{self.height:d}"
        return f"{self.num_frames:d} frames ({resolution} @ {self.frame_rate:.1f} FPS, {self.pixel_format})"


def probe_video(path: str | Path) -> VideoInfo:
    """Probe the resolution, frame rate, frame count, and pixel format of a video.

    Args:
        path: Path to the video file.

    Returns:
        Metadata of the first video stream.

    Raises:
        FileNotFoundError: If the file does not exist.
        RuntimeError: If the file has no video stream or the metadata is incomplete.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: '{path}'")

    _, ffprobe = find_ffmpeg()
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,pix_fmt,avg_frame_rate,nb_frames",
        "-of",
        "json",
        str(path),
    ]
    metadata = json.loads(sp.run(cmd, check=True, capture_output=True, text=True).stdout)
    streams = metadata.get("streams")
    if not streams:
        raise RuntimeError(f"No video stream found in '{path}'")
    stream = streams[0]

    # Frame rate is reported as a rational number, e.g., '24000/1001'
    frame_rate = stream.get("avg_frame_rate")
    if frame_rate is None:
        raise RuntimeError(f"Frame rate not found in '{path}'")
    numerator, _, denominator = frame_rate.partition("/")
    if not (numerator.isdigit() and denominator.isdigit() and int(denominator) != 0):
        raise RuntimeError(f"Invalid frame rate '{frame_rate}' in '{path}'")

    # Frame count is read from the container (not available for all container formats)
    num_frames = stream.get("nb_frames")
    if num_frames is None or not num_frames.isdigit():
        raise RuntimeError(f"Number of frames not found in '{path}'")

    pixel_format = stream.get("pix_fmt")
    if pixel_format is None:
        raise RuntimeError(f"Pixel format not found in '{path}'")

    return VideoInfo(
        width=int(stream["width"]),
        height=int(stream["height"]),
        frame_rate=int(numerator) / int(denominator),
        num_frames=int(num_frames),
        pixel_format=pixel_format,
    )
