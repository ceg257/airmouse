# 复制自：交接工作\airmouse\3_光标操作\legacy_v73\rec\rk_protocol.py（未改动逻辑）
# 只有 infer_realtime.py --tcp 模式需要它；板上推流解析协议用。
"""rk_protocol.py — 解析 rk_stream 通过 TCP 推送的 ResearchKit 二进制帧。

协议（小端，见 ~/rk_stream.c 头部注释）：
  帧头 8 字节：magic "RK"(0x52 0x4B) | version(1) | type | flags | reserved | length(u16 LE)
  type: 0x10 = EMG, 0x11 = IMU, 0xF0 = 心跳(无载荷)
  EMG 载荷 225 字节：start_timestamp_ms(u64) + sample_count(u8) + int16[12][9]
  IMU 载荷 225 字节：start_timestamp_ms(u64) + sample_count(u8) + int16[18][6]

两处“注释与实现不符”，以实现为准（这里是按实现解析的）：
  1. 注释写 "IMU payload 216 bytes"，实际发送 sizeof(缓冲区) = 8+1+18*6*2 = 225，与 EMG 相同。
     所以一律以 length 字段为准，不硬编码载荷长度。
  2. 缓冲区固定 12/18 个样本，但 sample_count 可能更小（帧尾未填满）。
     必须按 sample_count 截断，否则会把填充的零当成真实样本喂给模型。

rk_stream 是 TCP **客户端**（主动 connect 到 --server），所以本模块在树莓派上做 **服务端**。
"""
import socket
import struct
import threading

import numpy as np

MAGIC0, MAGIC1 = 0x52, 0x4B
TYPE_EMG, TYPE_IMU, TYPE_HEARTBEAT = 0x10, 0x11, 0xF0

EMG_CH, EMG_N = 9, 12
IMU_CH, IMU_N = 6, 18
PAYLOAD_MAX = 8 + 1 + max(EMG_N * EMG_CH, IMU_N * IMU_CH) * 2    # 225

_HEADER = struct.Struct("<BBBBBBH")     # magic0, magic1, ver, type, flags, rsvd, length


class Frame:
    """一个已解析的采样块。data 形状 (C, count)，float32，仍是设备原始 int16 量纲。"""

    __slots__ = ("kind", "ts_ms", "count", "data")

    def __init__(self, kind, ts_ms, count, data):
        self.kind = kind
        self.ts_ms = ts_ms
        self.count = count
        self.data = data


def _parse_payload(kind, payload):
    ts_ms, count = struct.unpack_from("<QB", payload, 0)
    n_ch = EMG_CH if kind == TYPE_EMG else IMU_CH
    n_max = EMG_N if kind == TYPE_EMG else IMU_N
    count = min(int(count), n_max)
    if count <= 0:
        return None
    body = payload[9:9 + n_max * n_ch * 2]
    if len(body) < n_max * n_ch * 2:        # 截断的帧，丢弃
        return None
    arr = np.frombuffer(body, dtype="<i2").reshape(n_max, n_ch)[:count]
    return Frame(kind, ts_ms, count, arr.T.astype(np.float32))   # -> (C, count)


class RKReassembler:
    """把 TCP 字节流切成完整帧。feed(chunk) -> [Frame, ...]。

    magic 对不上就逐字节滑动重同步：链路断开重连后常残留半帧，靠这个恢复对齐。
    """

    def __init__(self):
        self.buf = bytearray()
        self.bad = 0

    def feed(self, chunk):
        self.buf.extend(chunk)
        out = []
        while True:
            if len(self.buf) < 8:
                break
            if self.buf[0] != MAGIC0 or self.buf[1] != MAGIC1:
                del self.buf[0]
                self.bad += 1
                continue
            _, _, _, kind, _, _, length = _HEADER.unpack_from(self.buf, 0)
            if kind not in (TYPE_EMG, TYPE_IMU, TYPE_HEARTBEAT):
                del self.buf[0]
                self.bad += 1
                continue
            if len(self.buf) < 8 + length:
                break
            payload = bytes(self.buf[8:8 + length])
            del self.buf[:8 + length]
            if kind == TYPE_HEARTBEAT:
                out.append(Frame(TYPE_HEARTBEAT, 0, 0, None))
                continue
            fr = _parse_payload(kind, payload)
            if fr is not None:
                out.append(fr)
        return out


class TcpSource(threading.Thread):
    """监听 TCP 等待 rk_stream 连入，把解析出的帧交给 on_frame 回调。

    断线后回到 accept 等待重连（rk_stream 的心跳线程每 2s 重试一次）。
    """

    def __init__(self, host, port, on_frame, on_status=None, on_connect=None):
        super().__init__(daemon=True, name="rk-tcp")
        self.host, self.port = host, port
        self.on_frame = on_frame
        self.on_status = on_status or (lambda msg: None)
        self.on_connect = on_connect or (lambda: None)
        self.stopped = threading.Event()
        self.conn = None
        self.connected = False
        self.srv = None

    def stop(self):
        self.stopped.set()
        conn = self.conn
        if conn is not None:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        try:
            if self.srv:
                self.srv.close()
        except OSError:
            pass

    def run(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.port))
        srv.listen(2)
        srv.settimeout(0.5)
        self.srv = srv
        self.on_status(f"[tcp] listening on {self.host}:{self.port}")
        while not self.stopped.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self.conn = conn
            if self.stopped.is_set():
                conn.close()
                self.conn = None
                break
            self.connected = True
            self.on_status(f"[tcp] rk_stream connected from {addr[0]}:{addr[1]}")
            # 新会话 → 通知上层重置。rk_stream 每次重连，设备时间戳都从头开始，
            # 上层若沿用旧的时间基准算采样率，会把两段混在一起算错。
            self.on_connect()
            conn.settimeout(0.5)
            ras = RKReassembler()
            try:
                while not self.stopped.is_set():
                    try:
                        chunk = conn.recv(65536)
                    except socket.timeout:
                        continue
                    if not chunk or self.stopped.is_set():
                        break
                    for fr in ras.feed(chunk):
                        if self.stopped.is_set():
                            break
                        self.on_frame(fr)
            except OSError as e:
                self.on_status(f"[tcp] recv error: {e}")
            finally:
                self.connected = False
                self.conn = None
                try:
                    conn.close()
                except OSError:
                    pass
                self.on_status("[tcp] disconnected, waiting for rk_stream to reconnect")
        try:
            srv.close()
        except OSError:
            pass

