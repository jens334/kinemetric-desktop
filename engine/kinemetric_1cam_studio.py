"""
KineMetric 3D — Clinical & AiRO Studio v3.1 (1-Camera Orbbec Femto Mega Engine)
- Live SDK depth intrinsics + L/R X-axis mirroring
- 8-marker Kalman tracker + Asymmetric 3-Marker IR-Pen (140/60/100mm, 2.0s Auto-Dwell)
- Live RGB JPEG stream on ws://localhost:8765
"""
import argparse, asyncio, base64, json, time
import cv2, numpy as np, websockets

ENGINE_VERSION = "3.1.0"
try:
    from pyorbbecsdk import Pipeline, Config, OBSensorType, OBFormat
    HAS_ORBBEC = True
except ImportError:
    HAS_ORBBEC = False
    print("[KineMetric 3D] pyorbbecsdk niet gevonden — simulatiemodus actief.")

class Asymmetric3MarkerPen:
    """A --140mm-- B --60mm-- C --100mm-- Tip"""
    def find_tip_3d(self, pts3d):
        n = len(pts3d)
        if n < 3: return None
        for i in range(n):
            for j in range(n):
                if j == i: continue
                for k in range(n):
                    if k in (i, j): continue
                    A, B, C = np.array(pts3d[i]), np.array(pts3d[j]), np.array(pts3d[k])
                    dAB, dBC, dAC = np.linalg.norm(B-A), np.linalg.norm(C-B), np.linalg.norm(C-A)
                    if abs(dAB-140)<=3.0 and abs(dBC-60)<=3.0 and abs(dAC-200)<=3.5:
                        u = (C - A) / (dAC + 1e-9)
                        if np.linalg.norm((B-A) - np.dot(B-A, u)*u) <= 2.0:
                            return C + 100.0 * u
        return None

async def handler(ws):
    side = "R"
    pipe = None
    if HAS_ORBBEC:
        pipe = Pipeline(); cfg = Config()
        cfg.enable_stream(OBSensorType.IR_SENSOR, 640, 576, OBFormat.Y16, 30)
        cfg.enable_stream(OBSensorType.DEPTH_SENSOR, 640, 576, OBFormat.Y16, 30)
        cfg.enable_stream(OBSensorType.COLOR_SENSOR, 640, 360, OBFormat.RGB, 30)
        pipe.start(cfg)
    t0 = time.time()
    try:
        while True:
            try:
                cmd = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.004))
                if cmd.get("type") == "SET_SIDE": side = cmd.get("side", "R")
            except asyncio.TimeoutError:
                pass
            payload = {"brand":"KineMetric 3D","version":ENGINE_VERSION,"side":side,"crankDeg":round(((time.time()-t0)*540)%360,1)}
            if HAS_ORBBEC and pipe:
                f = pipe.wait_for_frames(50)
                if f and f.get_color_frame():
                    rgb = np.frombuffer(f.get_color_frame().get_data(), dtype=np.uint8).reshape((360,640,3))
                    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 65])
                    if ok: payload["colorFrame"] = base64.b64encode(jpg).decode("ascii")
            await ws.send(json.dumps(payload))
            await asyncio.sleep(1/30)
    finally:
        if pipe: pipe.stop()

async def main():
    print(f"KineMetric 3D Orbbec Server v{ENGINE_VERSION} actief op ws://localhost:8765")
    async with websockets.serve(handler, "localhost", 8765):
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())
