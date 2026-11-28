"""Reading and writing HDR10-style videos (BT.2020 primaries, PQ transfer) as linear RGB frames.

All frames exchanged with this module are float arrays of shape (H, W, 3) holding linear
BT.2020 RGB values in absolute luminance units (nits, cd/m^2). PQ decoding/encoding
(SMPTE ST 2084) is done in Python; ffmpeg's ``zscale`` filter handles the YCbCr <-> RGB
and limited <-> full range conversions.

Also provides a one-frame SDR image export (ffmpeg tone mapping) for previews and figures.
"""

import subprocess as sp
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from colour.models import eotf_inverse_ST2084, eotf_ST2084
from numpy.typing import NDArray
from tqdm import tqdm

from .ffmpeg import VideoInfo, find_ffmpeg, probe_video
from .image import center_crop_to_aspect

PQ_MAX_LUMINANCE = 10000.0  # nits; the largest luminance representable by the PQ transfer function
SDR_EXPORT_TONE_CURVES = ("mobius", "reinhard", "hable", "clip")  # ffmpeg `tonemap` curves
SDR_EXPORT_GAMUTS = ("sRGB", "P3", "BT2020")


class _FFmpegProcess:
    """Shared lifetime management for an ffmpeg subprocess driven through a pipe."""

    def __init__(self, cmd: list[str], **popen_kwargs):
        self.cmd = cmd
        self._proc = sp.Popen(cmd, stderr=sp.PIPE, bufsize=0, **popen_kwargs)
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None:
            self.close()
        else:
            # Do not mask the original exception with an ffmpeg error
            self._abort()

    def __del__(self):
        if not getattr(self, "_closed", True):
            self._abort()

    def _abort(self) -> None:
        """Terminate the subprocess without checking its exit status."""
        if self._closed:
            return
        self._closed = True
        for stream in (self._proc.stdin, self._proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        self._proc.kill()
        self._proc.wait()
        self._proc.stderr.close()

    def _finish(self) -> None:
        """Wait for the subprocess to exit and raise if it failed."""
        if self._closed:
            return
        self._closed = True
        try:
            stderr = self._proc.stderr.read()
            self._proc.wait(timeout=10.0)
            if self._proc.returncode != 0:
                message = stderr.decode("utf-8", "ignore") if stderr else ""
                raise RuntimeError(f"ffmpeg failed with exit code {self._proc.returncode}.\n{message}")
        finally:
            if self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait()
            self._proc.stderr.close()


class HDRVideoReader(_FFmpegProcess):
    """Iterate over the frames of an HDR video as linear BT.2020 RGB arrays.

    The video is decoded by ffmpeg into full-range 16-bit PQ-encoded RGB, which is then
    PQ-decoded to absolute luminance. Use as an iterator, preferably in a ``with`` block::

        with HDRVideoReader("video.mp4", start_frame=10, end_frame=20) as reader:
            for frame in reader:  # float64 array of shape (H, W, 3), in nits
                ...

    Attributes:
        path: Path to the video file.
        info: Metadata of the whole video.
        width, height, frame_rate: Shortcuts to ``info`` fields.
        start_frame, end_frame: Range of frames being read, ``[start_frame, end_frame)``.
        num_frames: Number of frames being read.
        flip_horizontal: Whether frames are mirrored left-right.
    """

    def __init__(
        self, path: str | Path, start_frame: int = 0, end_frame: int | None = None, flip_horizontal: bool = False
    ):
        """Start decoding.

        Args:
            path: Path to the video file. It must use BT.2020 primaries, the PQ transfer
                function, the BT.2020 non-constant-luminance matrix, and limited range.
            start_frame: Index of the first frame to read.
            end_frame: Index one past the last frame to read. ``None`` reads to the end of
                the video; values beyond the end are clipped to the video length.
            flip_horizontal: Mirror every frame left-right (e.g., for the mirrored display of
                the OST-AR rig). Frames are identical to decoding a losslessly mirrored video.
        """
        self.path = Path(path)
        self.flip_horizontal = flip_horizontal
        self.info: VideoInfo = probe_video(self.path)
        self.width, self.height, self.frame_rate = self.info.width, self.info.height, self.info.frame_rate

        total = self.info.num_frames
        end_frame = total if end_frame is None else min(end_frame, total)
        if not 0 <= start_frame < total:
            raise ValueError(f"'start_frame' must be in [0, {total}) but got {start_frame}.")
        if end_frame <= start_frame:
            raise ValueError(f"'end_frame' ({end_frame}) must be greater than 'start_frame' ({start_frame}).")
        self.start_frame, self.end_frame = start_frame, end_frame
        self.num_frames = end_frame - start_frame
        self._bytes_per_frame = self.width * self.height * 3 * 2  # rgb48le: 3 channels x 16 bits
        self._frames_read = 0

        # Two-stage seek: a fast input seek to 1 s before the start frame,
        # followed by an accurate output seek for the remaining offset
        start_time = start_frame / self.frame_rate
        coarse_seek = max(start_time - 1.0, 0.0)
        fine_seek = max(start_time - coarse_seek, 0.0)

        ffmpeg, _ = find_ffmpeg()
        video_filter = (
            "zscale="
            "primariesin=bt2020:transferin=smpte2084:matrixin=bt2020nc:rangein=tv:"
            "primaries=bt2020:transfer=smpte2084:range=pc,"
            "format=rgb48le"
        )
        cmd = [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-ss",
            f"{coarse_seek:.6f}",
            "-i",
            str(self.path),
            "-ss",
            f"{fine_seek:.6f}",
            "-map",
            "0:v:0",
            "-vf",
            video_filter,
            # Pass frames through without duplicating or dropping any
            "-fps_mode",
            "passthrough",
            "-frames:v",
            f"{self.num_frames:d}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb48le",
            "-",
        ]
        super().__init__(cmd, stdout=sp.PIPE)

    def __iter__(self):
        return self

    def __next__(self) -> NDArray[np.float64]:
        if self._closed:
            raise StopIteration
        buffer = self._read_frame_bytes()
        if buffer is None:
            self.close()
            raise StopIteration
        self._frames_read += 1

        pq_codes = np.frombuffer(buffer, dtype="<u2").reshape(self.height, self.width, 3)
        if self.flip_horizontal:
            pq_codes = pq_codes[:, ::-1]
        # C order: the same memory layout as an unmirrored frame, so downstream results are identical
        rgb_pq = pq_codes.astype(np.float64, order="C") / 65535.0
        return eotf_ST2084(rgb_pq)

    def __len__(self) -> int:
        return self.num_frames

    def _read_frame_bytes(self) -> bytes | None:
        """Read exactly one frame from the pipe, or return None at end of stream."""
        chunks, num_read = [], 0
        while num_read < self._bytes_per_frame:
            chunk = self._proc.stdout.read(self._bytes_per_frame - num_read)
            if not chunk:
                if num_read == 0:
                    return None
                raise RuntimeError(f"Unexpected end of stream: expected {self._bytes_per_frame} bytes, got {num_read}.")
            chunks.append(chunk)
            num_read += len(chunk)
        return b"".join(chunks)

    def close(self) -> None:
        """Stop decoding. Raises if ffmpeg failed after all requested frames were read."""
        if self._frames_read < self.num_frames and not self._closed:
            # Stopped early (or ffmpeg ended early): no exit status to check
            reached_eof = self._proc.stdout.read(1) == b""
            if not reached_eof:
                self._abort()
                return
        if self._proc.stdout is not None:
            self._proc.stdout.close()
        self._finish()


class HDRVideoWriter(_FFmpegProcess):
    """Encode linear BT.2020 RGB frames into an HDR video (HEVC, BT.2020, PQ, 10-bit).

    Frames are PQ-encoded to 16-bit integer codes in Python and piped to ffmpeg, which
    converts them to limited-range YCbCr with ``zscale`` and encodes them with x265.
    Use preferably in a ``with`` block::

        with HDRVideoWriter("out.mp4", width=1920, height=1080, frame_rate=24.0) as writer:
            for frame in frames:  # linear BT.2020 RGB in nits, shape (1080, 1920, 3)
                writer.write_frame(frame)

    If the output size differs from the input size, each frame is first center-cropped to
    the output aspect ratio and then resampled to the output size.
    """

    def __init__(
        self,
        path: str | Path,
        width: int,
        height: int,
        frame_rate: float,
        output_size: tuple[int, int] | None = None,
        pixel_format: str = "yuv444p10le",
        crf: int = 10,
        dither: str | None = None,
        resize_filter: str = "spline36",
        mastering_peak_luminance: float = 1000.0,
    ):
        """Start encoding.

        Args:
            path: Output path (an existing file is overwritten).
            width: Width of the input frames.
            height: Height of the input frames.
            frame_rate: Frame rate in frames per second.
            output_size: Output ``(width, height)``. Defaults to the input size.
            pixel_format: ``'yuv444p10le'`` (no chroma subsampling; HEVC Main 4:4:4 10) or
                ``'yuv420p10le'`` (HDR10; HEVC Main 10).
            crf: x265 constant rate factor (lower means higher quality).
            dither: ``zscale`` dithering mode for the 10-bit quantization: ``'ordered'``,
                ``'random'``, ``'error_diffusion'``, or ``None`` (no dithering).
            resize_filter: ``zscale`` resampling filter used when resizing, e.g.,
                ``'spline36'``, ``'lanczos'``, ``'bicubic'``, ``'bilinear'``, ``'point'``.
            mastering_peak_luminance: Peak luminance (nits) written to the HDR metadata
                (mastering display max luminance and MaxCLL; MaxFALL is set to 40% of it).
                Metadata only: pixel values are not affected.
        """
        if pixel_format not in ("yuv420p10le", "yuv444p10le"):
            raise ValueError(f"Unsupported pixel format '{pixel_format}' (expected 'yuv420p10le' or 'yuv444p10le').")
        if dither not in (None, "ordered", "random", "error_diffusion"):
            raise ValueError(f"Unsupported dithering mode '{dither}'.")
        output_width, output_height = output_size if output_size is not None else (width, height)
        if pixel_format == "yuv420p10le" and (output_width % 2 or output_height % 2):
            raise ValueError(f"'yuv420p10le' requires an even output size but got {output_width}x{output_height}.")

        self.path = Path(path)
        self.width, self.height, self.frame_rate = width, height, frame_rate
        self.output_width, self.output_height = output_width, output_height
        self._resize = (output_width, output_height) != (width, height)

        # Size of the frames sent to ffmpeg (after center cropping, before resampling)
        if self._resize:
            cropped = center_crop_to_aspect(np.empty((height, width, 3)), output_width, output_height)
            pipe_height, pipe_width = cropped.shape[:2]
        else:
            pipe_height, pipe_width = height, width

        # Color conversion (and optional resampling) to limited-range YCbCr
        resize_options = f"w={output_width:d}:h={output_height:d}:filter={resize_filter}:" if self._resize else ""
        chroma_location = ":chromal=topleft" if pixel_format == "yuv420p10le" else ""
        dither_option = f":dither={dither}" if dither is not None else ""
        video_filter = (
            f"zscale={resize_options}"
            "primariesin=bt2020:transferin=smpte2084:rangein=pc:"
            "primaries=bt2020:transfer=smpte2084:matrix=bt2020nc:range=tv"
            f"{chroma_location}{dither_option},"
            f"format={pixel_format}"
        )

        # x265 parameters, including HDR10 static metadata. The mastering display is
        # described with Display P3 primaries and a D65 white point; luminance in 0.0001 nits.
        max_luminance, min_luminance = int(mastering_peak_luminance * 10000), 1
        max_cll, max_fall = int(mastering_peak_luminance), int(0.4 * mastering_peak_luminance)
        profile_options = (
            "hdr10=1:hdr10_opt=1:profile=main10" if pixel_format == "yuv420p10le" else "profile=main444-10"
        )
        chroma_location_x265 = "chromaloc=2:" if pixel_format == "yuv420p10le" else ""
        quality_options = (
            f"crf={crf:d}:sao=1:intra=0:strong-intra-smoothing=1:deblock=0:0:bframes=4:b-adapt=2:"
            "rc-lookahead=40:cutree=1:aq-mode=2:cbqpoffs=0:crqpoffs=0:psy-rd=0.8:psy-rdoq=0.0:ref=3:scenecut=40:"
        )
        x265_params = (
            f"{profile_options}:repeat-headers=1:"
            "range=limited:log-level=1:"
            "colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:"
            f"{chroma_location_x265}"
            f"{quality_options}"
            "master-display=G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450):"
            f"L({max_luminance:d},{min_luminance:d}):max-cll={max_cll:d},{max_fall:d}"
        )

        ffmpeg, _ = find_ffmpeg()
        cmd = [
            ffmpeg,
            "-nostdin",
            "-y",
            # Raw 16-bit RGB frames from stdin
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb48le",
            "-video_size",
            f"{pipe_width:d}x{pipe_height:d}",
            "-framerate",
            f"{frame_rate:.6f}",
            "-i",
            "-",
            "-vf",
            video_filter,
            "-c:v",
            "libx265",
            "-pix_fmt",
            pixel_format,
            # Codec tag for compatibility with Apple players
            "-tag:v",
            "hvc1",
            # Container-level color metadata
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "smpte2084",
            "-colorspace",
            "bt2020nc",
            "-color_range",
            "tv",
            # Video only
            "-an",
            "-sn",
            "-dn",
            "-x265-params",
            x265_params,
            str(self.path),
        ]
        super().__init__(cmd, stdin=sp.PIPE)

    def write_frame(self, frame: NDArray) -> None:
        """Encode one frame.

        Args:
            frame: Linear BT.2020 RGB frame in nits, of shape (height, width, 3), with
                values in [0, 10000] (the PQ range).

        Raises:
            ValueError: If the frame has the wrong shape or values outside the PQ range.
        """
        if self._closed:
            raise RuntimeError("Cannot write to a closed HDRVideoWriter.")
        if frame.shape != (self.height, self.width, 3):
            raise ValueError(f"Expected a frame of shape ({self.height}, {self.width}, 3) but got {frame.shape}.")
        if self._resize:
            frame = center_crop_to_aspect(frame, self.output_width, self.output_height)
        if not np.all((frame >= 0.0) & (frame <= PQ_MAX_LUMINANCE)):  # also rejects NaN
            raise ValueError(
                f"Frame values must be in [0, {PQ_MAX_LUMINANCE:.0f}] nits (PQ range): "
                f"min={np.nanmin(frame):.6f}, max={np.nanmax(frame):.6f}, NaN={np.isnan(frame).any()}."
            )

        rgb_pq = eotf_inverse_ST2084(frame)
        pq_codes = np.clip(rgb_pq * 65535.0 + 0.5, 0.0, 65535.0).astype(np.uint16)
        self._proc.stdin.write(pq_codes.tobytes())

    def close(self) -> None:
        """Finish encoding. Raises if ffmpeg failed."""
        if self._closed:
            return
        try:
            self._proc.stdin.close()
        except OSError:
            pass  # ffmpeg already exited; its error is reported below
        self._finish()


def read_hdr_video_frame(path: str | Path, frame_index: int = 0) -> NDArray[np.float64]:
    """Read a single frame of an HDR video as linear BT.2020 RGB in nits.

    Args:
        path: Path to the video file.
        frame_index: Index of the frame to read.

    Returns:
        Frame of shape (H, W, 3), dtype float64.
    """
    with HDRVideoReader(path, start_frame=frame_index, end_frame=frame_index + 1) as reader:
        return next(reader)


def transcode_hdr_video(
    path_in: str | Path,
    paths_out: str | Path | Sequence[str | Path],
    frame_fn: Callable[[NDArray[np.float64], int], NDArray | Sequence[NDArray]],
    start_frame: int = 0,
    end_frame: int | None = None,
    flip_horizontal: bool = False,
    show_progress: bool = True,
    **writer_kwargs,
) -> None:
    """Decode an HDR video, process it frame by frame, and encode the result(s).

    One input frame can produce several output frames (one per output video), e.g., the
    same gamut-mapped frame under several ambient luminance levels.

    Args:
        path_in: Input HDR video.
        paths_out: One output path, or a sequence of output paths.
        frame_fn: Called as ``frame_fn(frame, frame_index)`` for every decoded frame
            (linear BT.2020 RGB in nits; ``frame_index`` counts from the start of the
            input video). Must return one frame if ``paths_out`` is a single path, or a
            sequence of frames, one per output path, otherwise.
        start_frame: Index of the first input frame to process.
        end_frame: Index one past the last input frame to process (``None``: to the end).
        flip_horizontal: Mirror the decoded frames left-right before ``frame_fn``.
        show_progress: Show a progress bar.
        **writer_kwargs: Passed to every :class:`HDRVideoWriter` (e.g., ``output_size``).
    """
    single_output = isinstance(paths_out, (str, Path))
    paths = [paths_out] if single_output else list(paths_out)

    with HDRVideoReader(path_in, start_frame, end_frame, flip_horizontal) as reader:
        writers = [
            HDRVideoWriter(path, reader.width, reader.height, reader.frame_rate, **writer_kwargs) for path in paths
        ]
        try:
            progress = tqdm(
                reader, total=len(reader), desc=f"Processing '{reader.path.name}'", disable=not show_progress
            )
            for offset, frame in enumerate(progress):
                frames_out = frame_fn(frame, reader.start_frame + offset)
                if single_output:
                    frames_out = [frames_out]
                if len(frames_out) != len(writers):
                    raise ValueError(f"'frame_fn' returned {len(frames_out)} frames for {len(writers)} outputs.")
                for writer, frame_out in zip(writers, frames_out, strict=True):
                    writer.write_frame(frame_out)
        except BaseException:
            for writer in writers:
                writer._abort()
            raise
        for writer in writers:
            writer.close()


def export_sdr_frame(
    video_path: str | Path,
    image_path: str | Path,
    peak_luminance: float,
    tone_curve: str = "mobius",
    target_gamut: str = "sRGB",
    frame_index: int = 0,
    flip_horizontal: bool = False,
) -> None:
    """Export one frame of an HDR (BT.2020, PQ) video as an SDR image using ffmpeg.

    The frame is linearized with ``peak_luminance`` mapped to the nominal SDR peak, tone
    mapped with ffmpeg's ``tonemap`` filter, converted to the target primaries, and
    encoded with the BT.709 transfer function. The image format follows the extension of
    ``image_path`` (e.g., ``.jpg``, ``.png``).

    Note:
        No ICC profile is embedded, so viewers interpret the image as sRGB even when
        ``target_gamut`` is ``'P3'`` or ``'BT2020'`` (see issue B7 in the project notes).

    Args:
        video_path: Input HDR video.
        image_path: Output image path (an existing file is overwritten).
        peak_luminance: Luminance (nits) treated as the nominal peak (ffmpeg ``npl``).
        tone_curve: ffmpeg tone-mapping curve: ``'mobius'``, ``'reinhard'``, ``'hable'``, or
            ``'clip'``.
        target_gamut: Output primaries: ``'sRGB'`` (BT.709), ``'P3'``, or ``'BT2020'``.
        frame_index: Index of the frame to export.
        flip_horizontal: Mirror the image left-right.
    """
    video_path, image_path = Path(video_path), Path(image_path)
    if tone_curve not in SDR_EXPORT_TONE_CURVES:
        raise ValueError(f"Unsupported tone curve '{tone_curve}' (expected one of {SDR_EXPORT_TONE_CURVES}).")
    if target_gamut not in SDR_EXPORT_GAMUTS:
        raise ValueError(f"Unsupported target gamut '{target_gamut}' (expected one of {SDR_EXPORT_GAMUTS}).")
    num_frames = probe_video(video_path).num_frames
    if not 0 <= frame_index < num_frames:
        raise ValueError(f"'frame_index' must be in [0, {num_frames}) but got {frame_index}.")

    filters = [
        f"select=eq(n\\,{frame_index:d})",
        f"zscale=transferin=smpte2084:primariesin=bt2020:matrixin=bt2020nc:transfer=linear:npl={peak_luminance:.6f}",
        f"tonemap={tone_curve}",
    ]
    if target_gamut == "sRGB":
        filters.append("zscale=transfer=bt709:primaries=bt709:matrix=bt709")
    elif target_gamut == "P3":
        filters.append("zscale=transfer=bt709:primaries=smpte432:matrix=bt709")
    else:
        filters.append("zscale=transfer=bt709")
    if flip_horizontal:
        filters.append("hflip")
    filters.append("format=yuvj420p")  # JPEG-compatible full-range YCbCr

    ffmpeg, _ = find_ffmpeg()
    cmd = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-map",
        "0:v:0",
        "-vf",
        ",".join(filters),
        "-fps_mode",
        "passthrough",
        "-frames:v",
        "1",
        "-y",
        str(image_path),
    ]
    result = sp.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed with exit code {result.returncode}:\n{result.stderr.decode('utf-8', 'ignore')}"
        )
