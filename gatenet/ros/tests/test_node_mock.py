#!/usr/bin/env python
"""Run gatenet_ros/node.py in topic mode against FAKE rclpy / sensor_msgs / std_msgs
modules (no ROS install). This exercises the node's own code -- parameters, remap
check, LatestSlot, worker thread, Image <-> numpy, stamps, latency, recorder --
but NOT real ROS behaviour (QoS, executors, DDS). Real ROS was not run.

    python tests/test_node_mock.py [--record-dir /tmp/x]
"""
import argparse
import glob
import os
import sys
import tempfile
import time
import types

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(HERE, "gatenet_ros")
sys.path.insert(0, PKG)


# ------------------------------------------------------------------ fake ROS
class _Stamp:
    def __init__(self, sec=0, nanosec=0):
        self.sec, self.nanosec = sec, nanosec


class _Header:
    def __init__(self):
        self.stamp, self.frame_id = _Stamp(), ""


class Image:
    def __init__(self):
        self.header = _Header()
        self.height = self.width = self.step = self.is_bigendian = 0
        self.encoding, self.data = "", b""


class Float32:
    def __init__(self, data=0.0):
        self.data = data


class _Log:
    def _p(self, lvl, m, **kw):
        print(f"[{lvl}] {m}")

    def info(self, m, **kw): self._p("INFO", m)
    def warn(self, m, **kw): self._p("WARN", m)
    def error(self, m, **kw): self._p("ERROR", m)


class _Time:
    def __init__(self, nanoseconds=0):
        self.nanoseconds = int(nanoseconds)

    def to_msg(self):
        return _Stamp(self.nanoseconds // 1_000_000_000, self.nanoseconds % 1_000_000_000)


class _Clock:
    def now(self):
        return _Time(time.time_ns())


class _Pub:
    def __init__(self, topic):
        self.topic, self.msgs = topic, []

    def publish(self, m):
        self.msgs.append(m)


OVERRIDES = {}


class Node:
    def __init__(self, name):
        self.pubs, self.subs = {}, {}

    def declare_parameter(self, k, default):
        return types.SimpleNamespace(value=OVERRIDES.get(k, default))

    def get_logger(self): return _Log()
    def get_clock(self): return _Clock()

    def create_publisher(self, typ, topic, qos):
        self.pubs[topic] = _Pub(topic)
        return self.pubs[topic]

    def create_subscription(self, typ, topic, cb, qos):
        self.subs[topic] = cb

    def destroy_node(self): pass


def _install_fake_ros():
    rclpy = types.ModuleType("rclpy")
    rclpy.init = lambda args=None: None
    rclpy.ok = lambda: True
    rclpy.shutdown = lambda: None
    rclpy.spin = lambda n: None
    m_node = types.ModuleType("rclpy.node"); m_node.Node = Node
    m_time = types.ModuleType("rclpy.time"); m_time.Time = _Time
    m_qos = types.ModuleType("rclpy.qos")
    m_qos.QoSProfile = lambda **kw: kw
    m_qos.HistoryPolicy = types.SimpleNamespace(KEEP_LAST=1)
    m_qos.ReliabilityPolicy = types.SimpleNamespace(BEST_EFFORT=2)
    m_qos.DurabilityPolicy = types.SimpleNamespace(VOLATILE=2)
    sm = types.ModuleType("sensor_msgs"); smm = types.ModuleType("sensor_msgs.msg"); smm.Image = Image
    st = types.ModuleType("std_msgs"); stm = types.ModuleType("std_msgs.msg"); stm.Float32 = Float32
    for k, v in {"rclpy": rclpy, "rclpy.node": m_node, "rclpy.time": m_time, "rclpy.qos": m_qos,
                 "sensor_msgs": sm, "sensor_msgs.msg": smm, "std_msgs": st, "std_msgs.msg": stm}.items():
        sys.modules[k] = v


def to_msg(img_bgr, stamp_ns):
    m = Image()
    m.header.stamp = _Stamp(stamp_ns // 1_000_000_000, stamp_ns % 1_000_000_000)
    m.height, m.width = img_bgr.shape[:2]
    m.encoding, m.step, m.data = "bgr8", img_bgr.shape[1] * 3, img_bgr.tobytes()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record-dir", default=tempfile.mkdtemp(prefix="gatenet_mock_"))
    a = ap.parse_args()
    _install_fake_ros()
    OVERRIDES.update({"input_mode": "topic", "image_topic": "/cam", "publish_mask_full": True,
                      "record": True, "record_dir": a.record_dir, "engine_file": ""})
    from gatenet_ros import node as N
    n = N.GateNetNode()
    cb = n.subs["/cam"]
    files = sorted(glob.glob(os.path.join(HERE, "samples", "images", "*.jpg")))
    fails, sent = 0, []
    for i, f in enumerate(files):
        stamp = 1_700_000_000_000_000_000 + i * 33_333_333
        cb(to_msg(cv2.imread(f), stamp))
        sent.append((f, stamp))
        t0 = time.time()
        while len(n.pubs["/gatenet/mask"].msgs) <= i and time.time() - t0 < 10:
            time.sleep(0.01)
    # burst: 5 frames while the worker is busy -> only the newest is processed
    n0 = len(n.pubs["/gatenet/mask"].msgs)
    img0 = cv2.imread(files[0])
    for j in range(5):
        cb(to_msg(img0, 1_800_000_000_000_000_000 + j))
    time.sleep(3)
    burst_out = n.pubs["/gatenet/mask"].msgs[n0:]
    n.destroy_node()

    masks = n.pubs["/gatenet/mask"].msgs[:len(files)]
    for (f, stamp), m in zip(sent, masks):
        name = os.path.splitext(os.path.basename(f))[0]
        exp = cv2.imread(os.path.join(HERE, "samples", "expected_64", name + ".png"), cv2.IMREAD_GRAYSCALE)
        got = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width)
        st = m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec
        bad = (got.shape != (64, 64) or m.encoding != "mono8" or int((got != exp).sum()) or st != stamp)
        fails += bool(bad)
        print(("OK  " if not bad else "FAIL"), name, m.width, m.height, m.encoding, "stamp kept", st == stamp)
    full = n.pubs["/gatenet/mask_full"].msgs[0]
    lat = [x.data for x in n.pubs["/gatenet/latency_ms"].msgs]
    rec = os.path.join(a.record_dir, os.listdir(a.record_dir)[0])
    n_rec = len(open(os.path.join(rec, "index.csv")).read().strip().splitlines()) - 1
    print(f"mask_full {full.width}x{full.height} {full.encoding}; latency msgs {len(lat)} "
          f"(stamps are synthetic, values meaningless here)")
    print(f"burst of 5 while busy -> published {len(burst_out)} (stamp of last sent: "
          f"{burst_out[-1].header.stamp.nanosec if burst_out else None}); slot dropped {n.slot.dropped}")
    print(f"recorder: {n_rec} rows in {rec}, frames {len(os.listdir(os.path.join(rec, 'frames')))}, "
          f"frame size {cv2.imread(glob.glob(os.path.join(rec, 'frames', '*'))[0]).shape}")
    ok = (fails == 0 and len(masks) == len(files) and full.width == 320 and full.height == 240
          and 1 <= len(burst_out) < 5 and n_rec == len(files) + len(burst_out))
    print("ALL OK" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
