import asyncio
import json
import math
import time
import numpy as np
import cv2
import websockets

try:
    import pyorbbecsdk as ob
    HAS_ORBBEC = True
except ImportError:
    HAS_ORBBEC = False

STATE = {
    "side": "right",
    "mode": "capture",
    "camera_connected": False,
    "intrinsics": {"fx": 504.2, "fy": 504.2, "cx": 320.0, "cy": 288.0},
}


class Kalman1D:
    def __init__(self, q=0.015, r=0.12):
        self.q = q
        self.r = r
        self.x = None
        self.p = 1.0

    def update(self, z):
        if self.x is None:
            self.x = float(z)
            return self.x
        self.p += self.q
        k = self.p / (self.p + self.r)
        self.x += k * (float(z) - self.x)
        self.p *= (1.0 - k)
        return self.x


FILTERS = {f"m{i}_{ax}": Kalman1D() for i in range(8) for ax in ("x", "y", "z")}


def detect_asymmetric_pen(pts_3d):
    """Detecteert de 3-marker IR-digitizer pen (140 mm / 60 mm / 100 mm tip)."""
    n = len(pts_3d)
    if n < 3:
        return None
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            for k in range(n):
                if k == i or k == j:
                    continue
                a, b, c = pts_3d[i], pts_3d[j], pts_3d[k]
                ab = b - a
                bc = c - b
                d_ab = np.linalg.norm(ab)
                d_bc = np.linalg.norm(bc)
                if not (132.0 <= d_ab <= 148.0 and 54.0 <= d_bc <= 66.0):
                    continue
                u_ab = ab / (d_ab + 1e-9)
                u_bc = bc / (d_bc + 1e-9)
                if np.dot(u_ab, u_bc) > 0.992:
                    tip = c + u_bc * 100.0
                    return {
                        "tip": [round(float(tip[0]), 1), round(float(tip[1]), 1), round(float(tip[2]), 1)],
                        "span_mm": round(float(d_ab + d_bc), 1),
                    }
    return None


def init_pipeline():
    if not HAS_ORBBEC:
        return None
    try:
        pipeline = ob.Pipeline()
        config = ob.Config()
        depth_profiles = pipeline.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
        ir_profiles = pipeline.get_stream_profile_list(ob.OBSensorType.IR_SENSOR)
        config.enable_stream(depth_profiles.get_default_video_stream_profile())
        config.enable_stream(ir_profiles.get_default_video_stream_profile())
        pipeline.start(config)
        cam_param = pipeline.get_camera_param()
        di = cam_param.depth_intrinsic
        STATE["intrinsics"] = {
            "fx": float(di.fx),
            "fy": float(di.fy),
            "cx": float(di.cx),
            "cy": float(di.cy),
        }
        STATE["camera_connected"] = True
        return pipeline
    except Exception:
        STATE["camera_connected"] = False
        return None


def read_frame(pipeline):
    if pipeline is None:
        return {"type": "telemetry", "camera_connected": False, "markers": [], "pen": None, "ts": time.time()}
    frames = pipeline.wait_for_frames(50)
    if frames is None:
        return {"type": "telemetry", "camera_connected": True, "markers": [], "pen": None, "ts": time.time()}

    ir_frame = frames.get_ir_frame()
    depth_frame = frames.get_depth_frame()
    if ir_frame is None or depth_frame is None:
        return {"type": "telemetry", "camera_connected": True, "markers": [], "pen": None, "ts": time.time()}

    w, h = ir_frame.get_width(), ir_frame.get_height()
    ir_img = np.frombuffer(ir_frame.get_data(), dtype=np.uint16).reshape((h, w))
    depth_img = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape((h, w))
    depth_scale = depth_frame.get_depth_scale()

    ir_8 = np.clip(ir_img / 16.0, 0, 255).astype(np.uint8)
    _, thresh = cv2.threshold(ir_8, 210, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    intr = STATE["intrinsics"]
    sign_x = -1.0 if STATE["side"] == "left" else 1.0
    pts_3d = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 6 or area > 900:
            continue
        m = cv2.moments(cnt)
        if m["m00"] == 0:
            continue
        u = int(m["m10"] / m["m00"])
        v = int(m["m01"] / m["m00"])
        z_mm = float(depth_img[min(v, h - 1), min(u, w - 1)]) * depth_scale
        if z_mm <= 200.0 or z_mm > 5000.0:
            continue
        x_mm = sign_x * (u - intr["cx"]) * z_mm / intr["fx"]
        y_mm = -(v - intr["cy"]) * z_mm / intr["fy"]
        pts_3d.append(np.array([x_mm, y_mm, z_mm]))

    pts_3d.sort(key=lambda p: p[1], reverse=True)
    pen = detect_asymmetric_pen(pts_3d)

    markers = []
    for idx, p in enumerate(pts_3d[:8]):
        fx_val = FILTERS[f"m{idx}_x"].update(p[0])
        fy_val = FILTERS[f"m{idx}_y"].update(p[1])
        fz_val = FILTERS[f"m{idx}_z"].update(p[2])
        markers.append([round(fx_val, 1), round(fy_val, 1), round(fz_val, 1)])

    return {
        "type": "telemetry",
        "camera_connected": True,
        "side": STATE["side"],
        "intrinsics": intr,
        "markers": markers,
        "pen": pen,
        "ts": time.time(),
    }


CLIENTS = set()


async def ws_handler(websocket, *args):
    CLIENTS.add(websocket)
    try:
        async for message in websocket:
            data = json.loads(message)
            if "side" in data:
                STATE["side"] = data["side"]
            if "mode" in data:
                STATE["mode"] = data["mode"]
    except Exception:
        pass
    finally:
        CLIENTS.discard(websocket)


async def broadcast_loop():
    pipeline = init_pipeline()
    while True:
        if pipeline is None and HAS_ORBBEC:
            pipeline = init_pipeline()
        payload = json.dumps(read_frame(pipeline))
        if CLIENTS:
            await asyncio.gather(*(c.send(payload) for c in list(CLIENTS)), return_exceptions=True)
        await asyncio.sleep(1.0 / 30.0)


async def main():
    async with websockets.serve(ws_handler, "localhost", 8765):
        await broadcast_loop()


if __name__ == "__main__":
    asyncio.run(main())
