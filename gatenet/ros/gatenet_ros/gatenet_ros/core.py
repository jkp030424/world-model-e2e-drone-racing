"""ROS-free processing core of gatenet_node.

Everything here runs without rclpy so it can be tested on a Mac / plain Python.
The image path itself is NOT reimplemented: every stage is the function from
handoff_boseong_v2/gatenet_rt/pipeline.py (copied unchanged into gatenet_rt/).

    frame (BGR, 1640x1232 or 320x240)
      -> pipeline.scale_cpu      (INTER_AREA to 320x240; 320x240 passes through)
      -> pipeline.Undistort      (remap with configs/remap_320x240.npz)
      -> pipeline.preprocess     (RGB float /255, 1x3x240x320)
      -> backend                 (pipeline.TrtBackend, else pipeline.OnnxBackend)
      -> pipeline.postprocess    (sigmoid >= 0.5 -> 240x320 {0,1})
      -> pipeline.to64           (INTER_AREA 64x64 -> >= 0.5 -> {0,255})
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass

import numpy as np

from .gatenet_rt import pipeline as P
from .gatenet_rt.camera320 import Camera320

SENSOR_WH = (P.SENSOR_W, P.SENSOR_H)
NET_WH = (P.NET_W, P.NET_H)


# --------------------------------------------------------------------------
# remap: npz must equal what gatenet_K.yaml + calibration give
# --------------------------------------------------------------------------
def check_remap(remap_file: str, gatenet_K_file: str, tol: float = 1e-3) -> dict:
    """Camera320(gatenet_K_file) re-verifies every K (raises on mismatch) and
    rebuilds the 320x240 map; the npz must match it. Returns a small report."""
    cam = Camera320(gatenet_K_file)
    mx, my = cam.maps(1)
    z = np.load(remap_file, allow_pickle=False)
    d = float(max(np.abs(z["map_x"] - mx).max(), np.abs(z["map_y"] - my).max()))
    if d > tol:
        raise RuntimeError(f"{remap_file} does not match {gatenet_K_file} "
                           f"(max map diff {d:.4g} px) -- run tools/make_remap.py")
    return {"calib_file": cam.calib_path, "target_K": cam.cfg["target_K"],
            "max_map_diff_px": d, "margins_px": cam.margins(1)}


# --------------------------------------------------------------------------
# backend: TensorRT engine first, else ONNX Runtime
# --------------------------------------------------------------------------
def make_backend(engine_file: str | None, onnx_file: str | None, log=print):
    """Create in the thread that will run inference (pycuda.autoinit binds the
    CUDA context to the creating thread)."""
    if engine_file and os.path.isfile(engine_file):
        try:
            b = P.TrtBackend(engine_file)
            log(f"backend: {b.info}")
            return b
        except Exception as e:      # tensorrt / pycuda missing, wrong TRT version ...
            log(f"TensorRT engine not usable ({type(e).__name__}: {e}); falling back to ONNX Runtime")
    elif engine_file:
        log(f"no TensorRT engine at {engine_file}; using ONNX Runtime")
    if not onnx_file or not os.path.isfile(onnx_file):
        raise FileNotFoundError(f"ONNX model not found: {onnx_file}")
    b = P.OnnxBackend(onnx_file)
    log(f"backend: {b.info}")
    return b


# --------------------------------------------------------------------------
# one frame
# --------------------------------------------------------------------------
@dataclass
class Result:
    mask64: np.ndarray       # 64x64 uint8 {0,255}
    mask_full: np.ndarray    # 240x320 uint8 {0,255}, undistorted (gatenet_K) frame
    small: np.ndarray        # 240x320 BGR as it entered undistort (= recorded frame)
    infer_ms: float          # scale..to64 wall time


class GateNetCore:
    def __init__(self, remap_file: str, backend):
        self.undistort = P.Undistort(remap_file)
        self.backend = backend

    def process(self, frame_bgr: np.ndarray) -> Result:
        t0 = time.perf_counter()
        small = P.scale_cpu(frame_bgr)
        m01 = P.postprocess(self.backend(P.preprocess(self.undistort(small))))
        m64 = P.to64(m01)
        return Result(m64, (m01 * 255).astype(np.uint8), small, (time.perf_counter() - t0) * 1e3)


def input_size_ok(h: int, w: int) -> bool:
    """The calibration is the full-FOV 1640x1232 mode; anything else 4:3 is
    only valid if it is that mode scaled (e.g. 320x240 from nvvidconv)."""
    return (w, h) in (SENSOR_WH, NET_WH)


# --------------------------------------------------------------------------
# sensor_msgs/Image <-> numpy without cv_bridge
# --------------------------------------------------------------------------
def image_to_bgr(encoding: str, height: int, width: int, step: int, data) -> np.ndarray:
    enc = encoding.lower()
    ch = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4, "mono8": 1}.get(enc)
    if ch is None:
        raise ValueError(f"unsupported encoding {encoding!r} (bgr8/rgb8/bgra8/rgba8/mono8)")
    buf = np.frombuffer(data, np.uint8).reshape(height, step)[:, :width * ch]
    img = buf.reshape(height, width, ch) if ch > 1 else buf.reshape(height, width)
    import cv2
    if enc == "rgb8":
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if enc == "bgra8":
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if enc == "rgba8":
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    if enc == "mono8":
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(img)


# --------------------------------------------------------------------------
# keep only the newest frame
# --------------------------------------------------------------------------
class LatestSlot:
    """Single-slot mailbox: put() overwrites, get() waits. Frames that arrive
    while the worker is busy are dropped (counted), only the newest survives."""

    def __init__(self):
        self._cv = threading.Condition()
        self._item = None
        self.dropped = 0
        self.closed = False

    def put(self, item):
        with self._cv:
            if self._item is not None:
                self.dropped += 1
            self._item = item
            self._cv.notify()

    def get(self, timeout: float = 0.5):
        with self._cv:
            if self._item is None and not self.closed:
                self._cv.wait(timeout)
            item, self._item = self._item, None
            return item

    def close(self):
        with self._cv:
            self.closed = True
            self._cv.notify_all()


# --------------------------------------------------------------------------
# gst capture with buffer PTS
# --------------------------------------------------------------------------
def gst_pipeline_string(sensor_id: int, exposure_ms: float | None, fps: int,
                        interp: int | None, gain: float = 1.0) -> str:
    """pipeline.gst_pipeline() (unchanged) with the appsink named so we can pull
    GstSamples. `gain` != 1 only rewrites the fixed gainrange of that string."""
    s = P.gst_pipeline(sensor_id, exposure_ms, True, fps, interp)
    if exposure_ms is not None and gain != 1.0:
        s = s.replace('gainrange="1 1"', f'gainrange="{gain} {gain}"')
    return s.replace("appsink ", "appsink name=sink emit-signals=false ", 1)


class GstCapture:
    """nvarguscamerasrc -> nvvidconv 320x240 -> appsink, pulled with PyGObject so
    the buffer PTS is available (cv2.VideoCapture does not expose it).

    read() -> (frame_bgr 240x320, sensor_time_ns on CLOCK_REALTIME or None)
    PTS is running time; base_time + PTS is on the pipeline clock, which for
    GstSystemClock is CLOCK_MONOTONIC. Adding (realtime - monotonic) puts it on
    the ROS (system) clock.
    """

    def __init__(self, pipeline_str: str):
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init(None)
        self.Gst = Gst
        self.str = pipeline_str
        self.pipe = Gst.parse_launch(pipeline_str)
        self.sink = self.pipe.get_by_name("sink")
        if self.pipe.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("could not start pipeline:\n" + pipeline_str)

    def read(self, timeout_s: float = 1.0):
        Gst = self.Gst
        sample = self.sink.emit("try-pull-sample", int(timeout_s * Gst.SECOND))
        if sample is None:
            return None, None
        buf = sample.get_buffer()
        s = sample.get_caps().get_structure(0)
        w, h = s.get_value("width"), s.get_value("height")
        ok, info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return None, None
        try:
            stride = len(info.data) // h
            frame = np.frombuffer(info.data, np.uint8).reshape(h, stride)[:, :w * 3] \
                      .reshape(h, w, 3).copy()
        finally:
            buf.unmap(info)
        stamp_ns = None
        clock = self.pipe.get_clock()
        if buf.pts != Gst.CLOCK_TIME_NONE and clock is not None:
            # the pipeline clock must be CLOCK_MONOTONIC (GstSystemClock default);
            # checked by comparing it with time.monotonic_ns() instead of trusting it
            if abs(clock.get_time() - time.monotonic_ns()) < 50_000_000:
                mono_ns = self.pipe.get_base_time() + buf.pts
                stamp_ns = mono_ns + (time.time_ns() - time.monotonic_ns())
        return frame, stamp_ns

    def release(self):
        self.pipe.set_state(self.Gst.State.NULL)


class Cv2Capture:
    """Fallback when PyGObject is missing: pipeline.Camera (cv2) unchanged.
    No PTS -> the caller stamps with arrival time and says so."""

    def __init__(self, sensor_id, exposure_ms, fps, interp):
        self.cam = P.Camera(sensor_id, exposure_ms, True, fps, interp)
        self.str = self.cam.pipeline

    def read(self, timeout_s: float = 1.0):
        frame, _, _ = self.cam.read()
        return frame, None

    def release(self):
        self.cam.release()
