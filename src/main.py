"""
Smart Desk - vision + IoT link
  camera (USB webcam) -> find workspace (4 ArUco markers, or 4 black squares) -> detect object
  -> send target to the ESP32-S3 (USB serial or Wi-Fi UDP) 5x per second
  -> show every message sent/received in the window (tile 4) and the terminal.

Keys (click the window first):
  b = lock workspace + capture empty-desk background     r = reset
  h = tell ESP32 "carriage is at home (0,0) now"           s = stop + pause sending targets
  1-4 = manual test targets (calibration)                  a = back to auto mode
  q / Esc = quit
"""
import itertools
import socket
import threading
import time
from collections import deque

import cv2
import numpy as np

# =================== CAMERA ===================
# "auto" = first USB webcam (skips the MacBook camera, iPhone/Continuity and DroidCam)
# or a number (0, 1, 2 ... as listed at startup), or a URL string for DroidCam.
CAMERA_SOURCE = "auto"
CAMERA_SKIP = ("facetime", "iphone", "droidcam", "desk view", "continuity", "obs", "camo")
CAMERA_RES = (1280, 720)         # asked from the webcam; it falls back if it can't

# =================== ESP32 LINK ===================
LINK = "serial"                    # "wifi" (ESP32 network "SmartDesk") or "serial" (USB cable)
ESP_IP = "192.168.4.1"           # Wi-Fi: ESP32's own network "SmartDesk" uses 192.168.4.1
ESP_PORT = 4210
SERIAL_PORT = None               # None = auto-find the ESP32 USB port
SERIAL_BAUD = 115200
SEND_HZ = 5                      # how often we send to the ESP32
PRINT_TRAFFIC = True             # print every TX/RX line in the terminal

# =================== WORKSPACE ===================
# Corners = 4 printed ArUco markers (DICT_5X5_50, IDs 0-3, 15 mm), one per desk corner.
# Any marker can go in any corner, any rotation. ID 4 is a spare.
# WORKSPACE_MM = distance between the INNER corners of the markers (the corner of each
# marker pointing to the middle of the desk). MEASURE IT on the real desk.
CORNER_MODE = "aruco"            # "aruco" = printed markers, "squares" = 4 black squares
# Real gantry limits, measured with smart_desk_limits.ino. The charger can NEVER go past these.
GANTRY_TRAVEL_MM = (104.4, 105.8)
# Distance between the INNER marker corners: (left-right, top-bottom) as the camera sees it.
WORKSPACE_MM = (205, 200)        # <-- 20.5 x 20 cm marker box
# Where the charger's HOME position (gantry 0,0) is, in mm from the top-left inner marker
# corner. None = the reach area is centered in the marker box.
REACH_ORIGIN_MM = None           # e.g. (48, 46) if you measure it
MARKER_IDS = (0, 1, 2, 3)
_aruco_params = cv2.aruco.DetectorParameters()
_aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
ARUCO_DETECTOR = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50), _aruco_params)
EDGE_MARGIN = 4                  # px ignored along the cropped edges

# black-square detection (fractions of the camera frame area)
SQ_MIN_FRAC = 0.0003             # smallest square
SQ_MAX_FRAC = 0.03               # biggest square
SQ_MAX_ASPECT = 1.6              # long side / short side
SQ_MIN_FILL = 0.75               # blob area / its bounding box area
SQ_DARK_MAX = 100                # pixels darker than this can be "black"
SQ_MAX_SIZE_RATIO = 4.0          # the 4 squares must be about the same size

# =================== GANTRY ===================
# Gantry (0,0) in workspace mm (top-left of the reach area as the camera sees it).
GANTRY_ORIGIN_MM = (REACH_ORIGIN_MM if REACH_ORIGIN_MM is not None else
                    ((WORKSPACE_MM[0] - GANTRY_TRAVEL_MM[0]) / 2,
                     (WORKSPACE_MM[1] - GANTRY_TRAVEL_MM[1]) / 2))
GANTRY_FLIP_X = False
GANTRY_FLIP_Y = False
STABLE_SEC = 1.0                 # object must stay still this long ...
STABLE_MM = 5.0                  # ... within this many mm before the gantry moves
TEST_TARGETS = {ord("1"): (0, 0), ord("2"): (GANTRY_TRAVEL_MM[0], 0), ord("3"): (0, GANTRY_TRAVEL_MM[1]),
                ord("4"): (GANTRY_TRAVEL_MM[0] / 2, GANTRY_TRAVEL_MM[1] / 2)}   # home, right, bottom, center

# =================== DETECTION ===================
WARP_W = 800
WARP_H = int(WARP_W * WORKSPACE_MM[1] / WORKSPACE_MM[0])
MM_PER_PX = WORKSPACE_MM[0] / WARP_W

DIFF_L = 25                      # brightness change needed (~15 for white-on-white)
DIFF_CHROMA = 10                 # color change needed
SHADOW_MIN_RATIO = 0.45          # darker than this = real object, not shadow
MIN_SOLIDITY = 0.80
MIN_OBJECT_MM2 = 1200
PHONE_MIN_MM2 = 6000             # bigger = iPhone, smaller = AirPods

TILE_W, TILE_H = 420, 315
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ------------------------------------------------------------------ camera
def list_cameras():
    """Camera names in the same order OpenCV numbers them on macOS."""
    try:
        import AVFoundation
        devs = AVFoundation.AVCaptureDevice.devicesWithMediaType_(AVFoundation.AVMediaTypeVideo)
        return [str(d.localizedName()) for d in devs]
    except Exception:
        return []


def pick_camera():
    if CAMERA_SOURCE != "auto":
        print(f"Camera: {CAMERA_SOURCE}")
        return CAMERA_SOURCE
    names = list_cameras()
    for i, n in enumerate(names):
        print(f"  camera [{i}] {n}")
    for i, n in enumerate(names):
        if not any(k in n.lower() for k in CAMERA_SKIP):
            print(f"Using camera [{i}] {n}")
            return i
    print("No USB webcam found by name, using camera 0. Set CAMERA_SOURCE to the right number.")
    return 0


class Camera:
    """Reads the stream in a background thread so we always process the newest frame."""

    def __init__(self, source):
        if isinstance(source, str):                          # URL (DroidCam etc.)
            self.cap = cv2.VideoCapture(source)
        else:                                                # USB camera index
            self.cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_RES[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_RES[1])
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame, self.count, self.alive = None, 0, True
        self.lock = threading.Lock()
        if self.cap.isOpened():
            threading.Thread(target=self._run, daemon=True).start()

    def is_open(self):
        return self.cap.isOpened()

    def _run(self):
        while self.alive:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.count = f, self.count + 1
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return self.count, (None if self.frame is None else self.frame.copy())

    def release(self):
        self.alive = False
        time.sleep(0.05)
        self.cap.release()


# ------------------------------------------------------------------ link
class Link:
    """Text lines to/from the ESP32 over USB serial or UDP, with a live log."""

    def __init__(self):
        self.log = deque(maxlen=12)
        self.last_rx = 0.0
        self.last_status = "-"
        self.ser = self.sock = None
        self._buf = b""
        try:
            if LINK == "wifi":
                self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                self.sock.setblocking(False)
                self.desc = f"Wi-Fi UDP {ESP_IP}:{ESP_PORT}"
            else:
                import serial
                from serial.tools import list_ports
                # ESP32-S3 boards show up as usbserial / wchusbserial (UART port) or usbmodem (USB port)
                port = SERIAL_PORT or next((p.device for p in list_ports.comports()
                                            if any(k in p.device for k in
                                                   ("usbserial", "wchusbserial", "SLAB", "usbmodem"))), None)
                if port is None:
                    raise RuntimeError("no ESP32 USB port found - plugged in? data cable?")
                self.ser = serial.Serial()
                self.ser.port, self.ser.baudrate, self.ser.timeout = port, SERIAL_BAUD, 0
                self.ser.dtr = False          # don't hold the ESP32 in reset / boot mode
                self.ser.rts = False
                self.ser.open()
                time.sleep(1.5)               # ESP32 may restart when the port opens
                self.ser.reset_input_buffer()
                self.desc = f"USB serial {port}"
        except Exception as e:
            self.desc = f"NOT CONNECTED ({e})"
        print("ESP32 link:", self.desc)

    def _note(self, direction, line):
        stamp = time.strftime("%H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d}"
        self.log.append((direction, f"{stamp} {direction} {line}"))
        if PRINT_TRAFFIC:
            print(f"{stamp}  {'PC -> ESP32' if direction == 'TX' else 'ESP32 -> PC'}  {line}")

    def send(self, line):
        try:
            if self.sock:
                self.sock.sendto((line + "\n").encode(), (ESP_IP, ESP_PORT))
            elif self.ser:
                self.ser.write((line + "\n").encode())
            else:
                return
            self._note("TX", line)
        except OSError as e:
            self._note("TX", f"{line}  (send failed: {e})")

    def poll(self):
        data = b""
        try:
            if self.sock:
                while True:
                    try:
                        data += self.sock.recvfrom(1024)[0]
                    except BlockingIOError:
                        break
            elif self.ser:
                data = self.ser.read(self.ser.in_waiting or 0)
        except OSError:
            return
        self._buf += data
        while b"\n" in self._buf:
            raw, self._buf = self._buf.split(b"\n", 1)
            line = raw.decode(errors="ignore").strip()
            if line:
                self.last_rx = time.time()
                if line.startswith("P,"):
                    self.last_status = line
                self._note("RX", line)

    def close(self):
        if self.ser:
            self.ser.close()
        if self.sock:
            self.sock.close()


# ------------------------------------------------------------------ workspace
def order_points(pts):
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)  # TL, TR, BR, BL


def find_squares(frame):
    """All dark, square-ish blobs in the frame."""
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    _, dark = cv2.threshold(gray, min(otsu, SQ_DARK_MAX), 255, cv2.THRESH_BINARY_INV)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = gray.shape[0] * gray.shape[1]
    squares = []
    for c in contours:
        area = cv2.contourArea(c)
        if not SQ_MIN_FRAC * frame_area < area < SQ_MAX_FRAC * frame_area:
            continue
        rect = cv2.minAreaRect(c)
        w, h = rect[1]
        if min(w, h) == 0 or max(w, h) / min(w, h) > SQ_MAX_ASPECT or area / (w * h) < SQ_MIN_FILL:
            continue
        squares.append({"center": np.float32(rect[0]), "area": area, "box": cv2.boxPoints(rect)})
    return squares


def find_workspace_squares(frame):
    """Returns (quad or None, all square candidates, the 4 chosen squares)."""
    squares = find_squares(frame)
    if len(squares) < 4:
        return None, squares, []
    cands = sorted(squares, key=lambda s: -s["area"])[:10]
    min_hull = 0.05 * frame.shape[0] * frame.shape[1]
    best, best_area = None, 0
    for combo in itertools.combinations(cands, 4):      # outermost 4 similar squares win
        areas = [s["area"] for s in combo]
        if max(areas) / min(areas) > SQ_MAX_SIZE_RATIO:
            continue
        hull = cv2.convexHull(np.float32([s["center"] for s in combo]))
        if len(hull) != 4:
            continue
        a = cv2.contourArea(hull)
        if a > max(best_area, min_hull):
            best, best_area = combo, a
    if best is None:
        return None, squares, []
    middle = np.mean([s["center"] for s in best], axis=0)
    inner = [s["box"][np.argmin(np.linalg.norm(s["box"] - middle, axis=1))] for s in best]
    return order_points(np.array(inner)), squares, list(best)


def find_workspace_aruco(frame):
    """Returns (quad or None, all detected markers, the 4 corner markers)."""
    corners, ids, _ = ARUCO_DETECTOR.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return None, [], []
    found, chosen = [], {}
    for c, i in zip(corners, ids.ravel()):
        box = c.reshape(4, 2).astype(np.float32)
        m = {"center": box.mean(axis=0), "area": cv2.contourArea(box), "box": box, "id": int(i)}
        found.append(m)
        if int(i) in MARKER_IDS:
            chosen[int(i)] = m
    if len(chosen) < 4:
        return None, found, list(chosen.values())
    # inner corner = the corner of each marker closest to the middle of all 4 markers
    middle = np.mean([m["center"] for m in chosen.values()], axis=0)
    inner = [m["box"][np.argmin(np.linalg.norm(m["box"] - middle, axis=1))] for m in chosen.values()]
    return order_points(np.array(inner)), found, list(chosen.values())


def find_workspace(frame):
    if CORNER_MODE == "aruco":
        return find_workspace_aruco(frame)
    return find_workspace_squares(frame)


def ws_to_gantry(x_mm, y_mm):
    """Workspace mm -> gantry mm. Returns (gx, gy, reachable); clamped to the travel area."""
    gx = x_mm - GANTRY_ORIGIN_MM[0]
    gy = y_mm - GANTRY_ORIGIN_MM[1]
    if GANTRY_FLIP_X:
        gx = GANTRY_TRAVEL_MM[0] - gx
    if GANTRY_FLIP_Y:
        gy = GANTRY_TRAVEL_MM[1] - gy
    reachable = 0 <= gx <= GANTRY_TRAVEL_MM[0] and 0 <= gy <= GANTRY_TRAVEL_MM[1]
    gx = min(max(gx, 0), GANTRY_TRAVEL_MM[0])
    gy = min(max(gy, 0), GANTRY_TRAVEL_MM[1])
    return gx, gy, reachable


def draw_travel_area(img):
    x0, y0 = (int(v / MM_PER_PX) for v in GANTRY_ORIGIN_MM)
    x1 = int((GANTRY_ORIGIN_MM[0] + GANTRY_TRAVEL_MM[0]) / MM_PER_PX)
    y1 = int((GANTRY_ORIGIN_MM[1] + GANTRY_TRAVEL_MM[1]) / MM_PER_PX)
    cv2.rectangle(img, (x0, y0), (x1, y1), (255, 0, 255), 2)
    cv2.putText(img, "charger reach", (x0 + 5, y0 + 25), FONT, 0.7, (255, 0, 255), 2)


# ------------------------------------------------------------------ detection
def to_lab(img):
    return cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)


def capture_background(cam, M, n=30, timeout=10):
    acc, got, last, t0 = None, 0, -1, time.time()
    while got < n and time.time() - t0 < timeout:
        count, frame = cam.read()
        if frame is None or count == last:
            time.sleep(0.005)
            continue
        last = count
        lab = to_lab(cv2.warpPerspective(frame, M, (WARP_W, WARP_H)))
        acc = lab if acc is None else acc + lab
        got += 1
    if got == 0:
        raise RuntimeError("No frames captured for background")
    return acc / got


REJECTED = []                         # blobs thrown away last frame (shown in tile 6)


def detect(warp, bg_lab):
    REJECTED.clear()
    L, a, b = cv2.split(to_lab(warp))
    Lb, ab, bb = cv2.split(bg_lab)

    ratio = (L + 1) / (Lb + 1)
    gain = np.median(ratio)              # compensates auto-exposure drift
    ratio /= gain
    dL = L / gain - Lb
    chroma = np.sqrt((a - ab) ** 2 + (b - bb) ** 2)

    changed = (np.abs(dL) > DIFF_L) | (chroma > DIFF_CHROMA)
    shadow = (dL < 0) & (ratio > SHADOW_MIN_RATIO) & (chroma < DIFF_CHROMA)
    shadow_d = cv2.dilate(shadow.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)

    fg = (changed & ~shadow_d).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)
    m = EDGE_MARGIN
    if m > 0:
        fg[:m, :] = 0; fg[-m:, :] = 0; fg[:, :m] = 0; fg[:, -m:] = 0

    vis = np.zeros((WARP_H, WARP_W, 3), np.uint8)
    vis[shadow & changed] = (200, 120, 0)    # blue = shadow, ignored
    vis[fg > 0] = (255, 255, 255)            # white = object

    objs = []
    if fg.mean() / 255 < 0.4:                # if >40% changed, lighting moved: ignore frame
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area_px = cv2.contourArea(c)
            area_mm2 = area_px * MM_PER_PX ** 2
            if area_mm2 < MIN_OBJECT_MM2:
                if area_mm2 > 150:
                    REJECTED.append((c, f"too small {area_mm2:.0f} mm2"))
                continue
            hull = cv2.contourArea(cv2.convexHull(c))
            if hull == 0 or area_px / hull < MIN_SOLIDITY:
                REJECTED.append((c, f"bad shape {area_px / max(hull, 1):.2f}"))
                continue
            (cx, cy), size, angle = cv2.minAreaRect(c)
            gx, gy, reach = ws_to_gantry(cx * MM_PER_PX, cy * MM_PER_PX)
            objs.append({
                "gantry": (gx, gy),
                "reachable": reach,
                "label": "iPhone" if area_mm2 >= PHONE_MIN_MM2 else "AirPods",
                "px": (int(cx), int(cy)),
                "mm": (cx * MM_PER_PX, cy * MM_PER_PX),
                "angle": angle,
                "area_mm2": area_mm2,
                "box": cv2.boxPoints(((cx, cy), size, angle)).astype(int),
            })
    return vis, objs


def pick_target(objs, prev):
    """One object to charge: reachable first, AirPods first, then closest to the last target."""
    if not objs:
        return None
    pool = [o for o in objs if o["reachable"]] or objs
    pool = [o for o in pool if o["label"] == "AirPods"] or pool
    if prev is not None:
        return min(pool, key=lambda o: np.hypot(o["gantry"][0] - prev[0], o["gantry"][1] - prev[1]))
    return max(pool, key=lambda o: o["area_mm2"])


# ------------------------------------------------------------------ UI
def blank(msg):
    img = np.zeros((TILE_H, TILE_W, 3), np.uint8)
    cv2.putText(img, msg, (15, TILE_H // 2), FONT, 0.6, (200, 200, 200), 1)
    return img


def tile(img, label):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    s = min(TILE_W / w, TILE_H / h)
    img = cv2.resize(img, (int(w * s), int(h * s)))
    canvas = np.zeros((TILE_H, TILE_W, 3), np.uint8)
    y, x = (TILE_H - img.shape[0]) // 2, (TILE_W - img.shape[1]) // 2
    canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
    cv2.putText(canvas, label, (8, 22), FONT, 0.6, (0, 255, 255), 2)
    cv2.rectangle(canvas, (0, 0), (TILE_W - 1, TILE_H - 1), (80, 80, 80), 1)
    return canvas


def link_tile(link, mode):
    img = np.zeros((TILE_H, TILE_W, 3), np.uint8)
    age = time.time() - link.last_rx if link.last_rx else None
    online = age is not None and age < 2
    cv2.putText(img, "4. IoT link  (" + mode + ")", (8, 22), FONT, 0.6, (0, 255, 255), 2)
    cv2.putText(img, link.desc[:48], (8, 44), FONT, 0.4, (200, 200, 200), 1)
    cv2.putText(img, "ESP32: " + ("ONLINE" if online else "NO REPLY"), (8, 66), FONT, 0.55,
                (0, 255, 0) if online else (0, 0, 255), 2)
    cv2.putText(img, "status: " + link.last_status, (8, 88), FONT, 0.45, (255, 255, 255), 1)
    y = 112
    for direction, text in list(link.log)[-9:]:
        cv2.putText(img, text[:52], (8, y), FONT, 0.4,
                    (255, 200, 0) if direction == "TX" else (0, 255, 0), 1)
        y += 21
    cv2.rectangle(img, (0, 0), (TILE_W - 1, TILE_H - 1), (80, 80, 80), 1)
    return img


# ------------------------------------------------------------------ main
def main():
    source = pick_camera()
    cam = Camera(source)
    if not cam.is_open():
        print(f"Could not open camera {source}. Plugged in? Try CAMERA_SOURCE = 0, 1, 2 ...")
        return
    link = Link()

    dst = np.array([[0, 0], [WARP_W - 1, 0], [WARP_W - 1, WARP_H - 1], [0, WARP_H - 1]], np.float32)
    quad, M, bg, locked = None, None, None, False
    target, history = None, deque()
    manual = None                      # manual test target (gx, gy) or None = auto
    paused = False                     # after "s": only heartbeats until "a"
    last_send = 0.0
    print("Click the window. Empty the workspace, press 'b' to lock it + capture background.")
    print("h = home here, s = stop, 1-4 = test targets, a = auto, r = reset, q = quit.")

    try:
        while True:
            link.poll()
            _, frame = cam.read()
            if frame is None:
                if cv2.waitKey(10) & 0xFF in (ord("q"), 27):
                    break
                continue

            # 1-2. workspace (4 black squares)
            found, squares, chosen = (None, [], []) if locked else find_workspace(frame)
            if not locked and found is not None:
                if quad is None or np.abs(found - quad).max() > 40:
                    quad = found
                else:
                    quad = (0.85 * quad + 0.15 * found).astype(np.float32)
                M = cv2.getPerspectiveTransform(quad, dst)

            overlay = frame.copy()
            for s in squares:
                cv2.polylines(overlay, [s["box"].astype(int)], True, (0, 200, 255), 1)
            for s in chosen:
                cv2.polylines(overlay, [s["box"].astype(int)], True, (0, 255, 0), 2)
                if "id" in s:
                    cx, cy = s["center"].astype(int)
                    cv2.putText(overlay, str(s["id"]), (int(cx) - 6, int(cy) - 12), FONT, 0.6, (0, 255, 0), 2)
            if not locked:
                what = "markers" if CORNER_MODE == "aruco" else "squares"
                cv2.putText(overlay, f"{what}: {len(squares)}  corners: {len(chosen)}/4", (10, 30),
                            FONT, 0.8, (0, 255, 0) if len(chosen) == 4 else (0, 0, 255), 2)
            if quad is not None:
                color = (0, 255, 255) if locked else (0, 255, 0)
                cv2.polylines(overlay, [quad.astype(int)], True, color, 2)

            # 3. crop
            warp = cv2.warpPerspective(frame, M, (WARP_W, WARP_H)) if M is not None else None

            # 5-6. change + result
            change_t = blank("press 'b' (empty desk)")
            result_t = blank("no workspace found")
            objs = []
            if warp is not None:
                result = warp.copy()
                draw_travel_area(result)
                if bg is not None:
                    vis, objs = detect(warp, bg)
                    for c, why in REJECTED:             # show WHY a blob was ignored
                        cv2.drawContours(result, [c], -1, (128, 128, 128), 2)
                        x, y, _, _ = cv2.boundingRect(c)
                        cv2.putText(result, why, (x, max(y - 8, 20)), FONT, 0.6, (128, 128, 128), 2)
                    change_t = vis
                    for o in objs:
                        color = (0, 255, 0) if o["label"] == "iPhone" else (255, 128, 0)
                        cv2.drawContours(result, [o["box"]], 0, color, 3)
                        cv2.circle(result, o["px"], 8, (0, 0, 255), -1)
                        tag = "" if o["reachable"] else " OUT"
                        cv2.putText(result, f'{o["label"]} G({o["gantry"][0]:.0f}, {o["gantry"][1]:.0f}){tag}',
                                    (max(o["px"][0] - 90, 5), max(o["px"][1] - 20, 25)), FONT, 0.8, color, 2)
                result_t = result

            # target + stability (object still for STABLE_SEC within STABLE_MM)
            now = time.time()
            chosen_obj = pick_target(objs, target)
            if chosen_obj is None:
                target = None
                history.clear()
            else:
                target = chosen_obj["gantry"]
                history.append((now, *target))
                while history and now - history[0][0] > STABLE_SEC:
                    history.popleft()
            stable = (target is not None and len(history) > 3
                      and now - history[0][0] > 0.8 * STABLE_SEC
                      and max(np.hypot(h[1] - np.mean([k[1] for k in history]),
                                       h[2] - np.mean([k[2] for k in history])) for h in history) < STABLE_MM)

            # send constantly
            if now - last_send >= 1.0 / SEND_HZ:
                last_send = now
                if paused:
                    link.send("N")
                elif manual is not None:
                    link.send(f"T,{manual[0]:.1f},{manual[1]:.1f},1")
                elif target is not None:
                    link.send(f"T,{target[0]:.1f},{target[1]:.1f},{int(stable)}")
                else:
                    link.send("N")

            warp_t = warp if warp is not None else blank("no workspace found")
            mode = ("PAUSED - press a" if paused else f"MANUAL {manual}" if manual is not None
                    else "AUTO, target stable" if stable else "AUTO")
            row1 = [tile(frame, "1. Camera feed"),
                    tile(overlay, "2. Corners " + ("(LOCKED)" if locked else "(live)")),
                    tile(warp_t, "3. Cropped - color")]
            row2 = [link_tile(link, mode),
                    tile(change_t, "5. Change (white=obj, blue=shadow)"),
                    tile(result_t, "6. Result")]
            cv2.imshow("Smart Desk", np.vstack([np.hstack(row1), np.hstack(row2)]))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key == ord("b"):
                if M is None:
                    print("Need all 4 corners visible first (tile 2 must say corners: 4/4).")
                else:
                    locked = True
                    bg = capture_background(cam, M)
                    print("Workspace locked, background captured.")
            elif key == ord("r"):
                locked, bg = False, None
                print("Reset.")
            elif key == ord("h"):
                link.send("H")
            elif key == ord("s"):
                manual, paused = None, True
                link.send("S")
                print("Stopped. Press a for auto.")
            elif key in TEST_TARGETS:
                manual, paused = TEST_TARGETS[key], False
                print(f"Manual test target {manual}")
            elif key == ord("a"):
                manual, paused = None, False
                print("Auto mode")
    except KeyboardInterrupt:
        pass
    finally:
        link.send("S")
        link.close()
        cam.release()
        cv2.destroyAllWindows()
        for _ in range(5):
            cv2.waitKey(1)


if __name__ == "__main__":
    main()