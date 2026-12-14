"""gatenet_node: camera -> GateNet -> 64x64 gate mask for the policy.

Threads
  input   gst: a capture thread pulls frames (+ buffer PTS) from nvarguscamerasrc
          topic: the Image subscription callback
          Both only drop the frame into a LatestSlot (newest wins).
  worker  takes the newest frame, runs core.GateNetCore, publishes.
The TensorRT/ONNX backend is created inside the worker thread (CUDA context).

All image processing is in core.py / gatenet_rt (no ROS there).
"""
from __future__ import annotations

import os
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Float32

from . import core
from .gatenet_rt.pipeline import Recorder

try:
    from ament_index_python.packages import get_package_share_directory
    _SHARE = get_package_share_directory("gatenet_ros")
except Exception:                      # running from the source tree
    _SHARE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = os.path.join(_SHARE, "configs")


def resolve(p: str) -> str:
    """'' stays ''; ~ expands; relative paths are relative to share/gatenet_ros/configs."""
    if not p:
        return ""
    p = os.path.expanduser(p)
    return p if os.path.isabs(p) else os.path.join(CONFIGS, p)


QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST,
                 depth=1, durability=DurabilityPolicy.VOLATILE)


class GateNetNode(Node):
    def __init__(self):
        super().__init__("gatenet_node")
        dp = self.declare_parameter
        self.p = {
            "input_mode": dp("input_mode", "gst").value,             # gst | topic
            "image_topic": dp("image_topic", "/camera/image_raw").value,
            "sensor_id": dp("sensor_id", 0).value,
            "fps": dp("fps", 30).value,
            "exposure_ms": dp("exposure_ms", 4.0).value,             # <= 0 -> auto exposure
            "gain": dp("gain", 1.0).value,
            "nvvidconv_interp": dp("nvvidconv_interp", 1).value,     # -1 -> plugin default
            "engine_file": resolve(dp("engine_file", "gatenet_240x320_fp16.plan").value),
            "onnx_file": resolve(dp("onnx_file", "gatenet_240x320.onnx").value),
            "remap_file": resolve(dp("remap_file", "remap_320x240.npz").value),
            "gatenet_K_file": resolve(dp("gatenet_K_file", "gatenet_K.yaml").value),
            "calib_file": resolve(dp("calib_file", "calib_1640x1232_v2.yaml").value),
            "frame_id": dp("frame_id", "gatenet_camera").value,
            "publish_mask_full": dp("publish_mask_full", False).value,
            "record": dp("record", False).value,
            "record_dir": os.path.expanduser(dp("record_dir", "~/gatenet_records").value),
        }
        p = self.p
        rep = core.check_remap(p["remap_file"], p["gatenet_K_file"])
        if os.path.realpath(rep["calib_file"]) != os.path.realpath(p["calib_file"]):
            raise RuntimeError(f"calib_file {p['calib_file']} differs from the one gatenet_K.yaml "
                               f"names ({rep['calib_file']}); edit gatenet_K.yaml calibration_file")
        self.get_logger().info(f"remap ok: target_K {rep['target_K']}, map diff {rep['max_map_diff_px']:.2e} px")

        self.pub_mask = self.create_publisher(Image, "/gatenet/mask", QOS)
        self.pub_full = self.create_publisher(Image, "/gatenet/mask_full", QOS) if p["publish_mask_full"] else None
        self.pub_lat = self.create_publisher(Float32, "/gatenet/latency_ms", QOS)

        self.slot = core.LatestSlot()
        self.recorder = None
        if p["record"]:
            d = os.path.join(p["record_dir"], time.strftime("%Y%m%d_%H%M%S"))
            self.recorder = Recorder(d)
            self.get_logger().info(f"recording to {d}")
        self.idx = 0
        self.n_pub = 0
        self.stats_t = time.monotonic()
        self.stamp_warned = False
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

        if p["input_mode"] == "gst":
            self.cap = self._open_gst()
            self.cap_thread = threading.Thread(target=self._capture, daemon=True)
            self.cap_thread.start()
        elif p["input_mode"] == "topic":
            self.cap = None
            self.create_subscription(Image, p["image_topic"], self._on_image, QOS)
            self.get_logger().info(f"subscribed to {p['image_topic']} (best effort, depth 1)")
        else:
            raise ValueError("input_mode must be gst or topic")

    # ---------------------------------------------------------------- input
    def _open_gst(self):
        p = self.p
        exp = p["exposure_ms"] if p["exposure_ms"] > 0 else None
        interp = p["nvvidconv_interp"] if p["nvvidconv_interp"] >= 0 else None
        try:
            cap = core.GstCapture(core.gst_pipeline_string(p["sensor_id"], exp, p["fps"], interp, p["gain"]))
        except ImportError:
            self.get_logger().warn("PyGObject (python3-gi) missing: using cv2 capture, "
                                   "stamps are ARRIVAL time, not sensor time")
            cap = core.Cv2Capture(p["sensor_id"], exp, p["fps"], interp)
        self.get_logger().info("gst: " + cap.str)
        return cap

    def _capture(self):
        while not self.stop.is_set():
            frame, stamp_ns = self.cap.read(1.0)
            if frame is None:
                continue
            if stamp_ns is None:
                if not self.stamp_warned:
                    self.get_logger().warn("no buffer PTS on the pipeline clock: stamping with arrival time")
                    self.stamp_warned = True
                stamp_ns = self.get_clock().now().nanoseconds
            self.slot.put((frame, stamp_ns, None))

    def _on_image(self, msg: Image):
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        self.slot.put((msg, stamp_ns, msg.header.stamp))

    # ---------------------------------------------------------------- worker
    def _work(self):
        p = self.p
        backend = core.make_backend(p["engine_file"], p["onnx_file"], self.get_logger().info)
        net = core.GateNetCore(p["remap_file"], backend)
        self.ready.set()
        while not self.stop.is_set() and rclpy.ok():
            item = self.slot.get(0.5)
            if item is None:
                continue
            src, stamp_ns, stamp_msg = item
            try:
                if isinstance(src, Image):
                    if not core.input_size_ok(src.height, src.width):
                        self.get_logger().error(f"input {src.width}x{src.height}: expected 1640x1232 "
                                                f"or 320x240 (calibration is the full-FOV mode)",
                                                throttle_duration_sec=5.0)
                        continue
                    frame = core.image_to_bgr(src.encoding, src.height, src.width, src.step, src.data)
                else:
                    frame = src
                r = net.process(frame)
            except Exception as e:
                self.get_logger().error(f"frame failed: {e}", throttle_duration_sec=5.0)
                continue
            self._publish(r, stamp_ns, stamp_msg)

    def _publish(self, r: core.Result, stamp_ns: int, stamp_msg):
        stamp = stamp_msg
        if stamp is None:
            stamp = Time(nanoseconds=stamp_ns).to_msg()
        self.pub_mask.publish(self._mono8(r.mask64, stamp))
        if self.pub_full is not None:
            self.pub_full.publish(self._mono8(r.mask_full, stamp))
        lat = (self.get_clock().now().nanoseconds - stamp_ns) / 1e6
        self.pub_lat.publish(Float32(data=float(lat)))
        if self.recorder is not None:
            self.recorder.put(self.idx, r.small, r.mask64, time.monotonic(), stamp_ns / 1e9)
        self.idx += 1
        self.n_pub += 1
        now = time.monotonic()
        if now - self.stats_t >= 5.0:
            self.get_logger().info(f"{self.n_pub / (now - self.stats_t):.1f} Hz, latency {lat:.1f} ms, "
                                   f"infer {r.infer_ms:.1f} ms, dropped {self.slot.dropped}")
            self.n_pub, self.stats_t = 0, now

    def _mono8(self, img, stamp) -> Image:
        m = Image()
        m.header.stamp = stamp
        m.header.frame_id = self.p["frame_id"]
        m.height, m.width = int(img.shape[0]), int(img.shape[1])
        m.encoding = "mono8"
        m.is_bigendian = 0
        m.step = m.width
        m.data = img.tobytes()
        return m

    def destroy_node(self):
        self.stop.set()
        self.slot.close()
        if self.cap is not None:
            self.cap.release()
        if self.recorder is not None:
            dropped = self.recorder.close()
            self.get_logger().info(f"recorder closed ({dropped} records dropped)")
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = GateNetNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
