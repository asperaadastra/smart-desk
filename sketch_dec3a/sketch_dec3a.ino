// Smart Desk - CoreXY gantry controller
// Board: ESP32-S3-N16R8 (Arduino IDE: "ESP32S3 Dev Module") + 2x A4988 (HW-134A)
//
// Commands come in over USB serial (115200) AND Wi-Fi UDP (port 4210):
//   T,x,y,s   target in gantry mm, s = 1 object is still (move) / 0 (wait) / 2 manual exact move
//   N         no object (heartbeat)
//   H         "carriage is at home now" -> position = (0,0)
//   S         stop where you are
// Sends back 5x per second:   P,x,y,STATE,LINK     (STATE = IDLE / MOVING / ARRIVED)
//
// LEDs + buzzer:
//   yellow ON = charger is moving
//   green  ON = charger has arrived under the device (goes off when it moves again
//               or when the device is taken off the desk)
//   buzzer: one beep when the charger arrives
//
// BEFORE POWER-ON: push the carriage by hand into the home corner (gantry 0,0).

#include <WiFi.h>
#include <WiFiUdp.h>

// ===================== WI-FI =====================
// 0 = off (USB cable only)
// 1 = ESP32 makes its OWN Wi-Fi network (no router/hotspot needed). Connect the Mac to it,
//     then in smart_desk.py: LINK = "wifi", ESP_IP = "192.168.4.1"
// 2 = ESP32 joins an existing 2.4 GHz Wi-Fi (WPA2 password network, not eduroam)
#define WIFI_MODE 1
const char AP_SSID[] = "SmartDesk";          // mode 1: network the ESP32 creates
const char AP_PASS[] = "smartdesk123";       // mode 1: at least 8 characters
const char STA_SSID[] = "YOUR_WIFI";         // mode 2
const char STA_PASS[] = "YOUR_PASSWORD";     // mode 2
const unsigned int UDP_PORT = 4210;

// ===================== PINS (ESP32-S3) =====================
// Safe GPIOs only: not 0/3/45/46 (boot pins), 19/20 (USB), 35-37 (PSRAM on N16R8), 43/44 (UART)
const int A_STEP = 4;      // Driver 1 STEP
const int A_DIR  = 5;      // Driver 1 DIR
const int B_STEP = 6;      // Driver 2 STEP
const int B_DIR  = 7;      // Driver 2 DIR
const int LED_YELLOW = 15; // ON = charger moving                    (via 220-330 ohm)
const int LED_GREEN  = 16; // ON = charger arrived under the device (via 220-330 ohm)
const int BUZZER_PIN = 17; // buzzer + (2-pin) or S / I/O (3-pin module)
const bool BUZZER_ACTIVE = true;       // true = beeps on plain DC. If it only clicks, set false
const bool BUZZER_LOW_TRIGGER = false; // 3-pin module that beeps when S is LOW (beeps at startup
                                       // and goes quiet on arrival) -> set true

// ===================== MOTION =====================
float STEPS_PER_MM = 2.75;                // calibrated with the 5 cm square test
// Limits: OFF. You set the reach by hand with the teach points in smart_desk.py, and Python
// never sends auto targets outside them. Set USE_LIMITS true to add hard limits here again.
const bool USE_LIMITS = false;
const float TRAVEL_X_MM = 104.4;
const float TRAVEL_Y_MM = 105.8;
// Speed (bigger number = slower). Steppers are stronger at low speed.
const unsigned long CRUISE_INTERVAL_US = 8000;   // time between steps at full speed (125 steps/s, ~45 mm/s)
const unsigned long START_INTERVAL_US  = 25000;  // slower when starting / stopping (no jerk)
const long RAMP_STEPS = 40;                      // steps used to speed up / slow down
const float DEADBAND_MM = 3.0;            // ignore target changes smaller than this

// Direction fixes (see calibration at the bottom of the file)
bool INVERT_A = false;
bool INVERT_B = false;
bool SWAP_AB  = false;
// ==================================================

WiFiUDP Udp;
bool wifiOk = false;
IPAddress peerIp;
uint16_t peerPort = 0;

long posA = 0, posB = 0, tgtA = 0, tgtB = 0;
long startA = 0, startB = 0;
int lastDirA = -1, lastDirB = -1;
unsigned long lastStepA = 0, lastStepB = 0;
float targetX = 0, targetY = 0;
bool wasMoving = false;
bool arrived = false;                  // charger is sitting under the device
const char *state = "IDLE";
unsigned long lastMsgMs = 0, lastStatusMs = 0;

char serialBuf[64];
int serialLen = 0;

// ---------- CoreXY math ----------
void mmToSteps(float x, float y, long &a, long &b) {
  float am = x + y;          // CoreXY: A = X + Y
  float bm = x - y;          //         B = X - Y
  if (SWAP_AB) { float t = am; am = bm; bm = t; }
  if (INVERT_A) am = -am;
  if (INVERT_B) bm = -bm;
  a = lround(am * STEPS_PER_MM);
  b = lround(bm * STEPS_PER_MM);
}

void stepsToMm(long a, long b, float &x, float &y) {
  float am = a / STEPS_PER_MM, bm = b / STEPS_PER_MM;
  if (INVERT_A) am = -am;
  if (INVERT_B) bm = -bm;
  if (SWAP_AB) { float t = am; am = bm; bm = t; }
  x = (am + bm) / 2.0;
  y = (am - bm) / 2.0;
}

void fmt1(float v, char *out);

void setTarget(float x, float y) {
  float cx = USE_LIMITS ? constrain(x, 0.0f, TRAVEL_X_MM) : x;
  float cy = USE_LIMITS ? constrain(y, 0.0f, TRAVEL_Y_MM) : y;
  if (cx != x || cy != y) {              // asked to go outside the limits -> stop at the edge
    char a[16], b[16], c[16], d[16], msg[80];
    fmt1(x, a); fmt1(y, b); fmt1(cx, c); fmt1(cy, d);
    snprintf(msg, sizeof(msg), "LIMIT: (%s, %s) is outside, going to (%s, %s)", a, b, c, d);
    Serial.println(msg);
  }
  x = cx; y = cy;
  targetX = x; targetY = y;
  mmToSteps(x, y, tgtA, tgtB);
  startA = posA; startB = posB;
}

// one non-blocking step for one motor if it's time (with start/stop ramp)
void serviceMotor(int stepPin, int dirPin, long &pos, long tgt, long start,
                  unsigned long &last, int &lastDir) {
  if (pos == tgt) return;
  long done = labs(pos - start), left = labs(tgt - pos);
  long r = (done < left) ? done : left;
  unsigned long interval = (r >= RAMP_STEPS) ? CRUISE_INTERVAL_US
      : START_INTERVAL_US - (START_INTERVAL_US - CRUISE_INTERVAL_US) * r / RAMP_STEPS;
  unsigned long now = micros();
  if (now - last < interval) return;
  int dir = (tgt > pos) ? 1 : 0;
  if (dir != lastDir) {
    digitalWrite(dirPin, dir ? HIGH : LOW);
    delayMicroseconds(5);                  // A4988 needs DIR set before STEP
    lastDir = dir;
  }
  digitalWrite(stepPin, HIGH);
  delayMicroseconds(3);
  digitalWrite(stepPin, LOW);
  pos += dir ? 1 : -1;
  last = now;
}

// ---------- buzzer (non-blocking) ----------
int beepsLeft = 0;
unsigned long beepNextMs = 0;
bool beepOn = false;

void beep(int times) { beepsLeft = times; beepNextMs = 0; }

void buzzerWrite(bool on) {
  if (!BUZZER_ACTIVE) {                  // passive buzzer needs a tone
    if (on) tone(BUZZER_PIN, 2500); else noTone(BUZZER_PIN);
  } else {
    digitalWrite(BUZZER_PIN, (on != BUZZER_LOW_TRIGGER) ? HIGH : LOW);
  }
}

void serviceBuzzer(unsigned long ms) {
  if (beepsLeft == 0 && !beepOn) return;
  if (ms < beepNextMs) return;
  if (beepOn) {                          // end of a beep -> short pause
    buzzerWrite(false);
    beepOn = false;
    beepNextMs = ms + 100;
  } else if (beepsLeft > 0) {            // start next beep
    buzzerWrite(true);
    beepOn = true;
    beepsLeft--;
    beepNextMs = ms + 120;
  }
}

// ---------- messages ----------
void fmt1(float v, char *out) {          // float -> "12.3"
  long t = lround(v * 10);
  const char *sign = (t < 0) ? "-" : "";
  if (t < 0) t = -t;
  snprintf(out, 16, "%s%ld.%ld", sign, t / 10, t % 10);
}

void sendLine(const char *line) {
  Serial.println(line);
  if (wifiOk && peerPort != 0) {
    Udp.beginPacket(peerIp, peerPort);
    Udp.print(line);
    Udp.print("\n");
    Udp.endPacket();
  }
}

void handleLine(char *line, bool fromWifi) {
  while (*line == ' ') line++;
  if (*line == 0) return;
  lastMsgMs = millis();
  if (fromWifi) { Serial.print("RX wifi: "); Serial.println(line); }

  char cmd = toupper(line[0]);
  if (cmd == 'T') {
    char *p = strchr(line, ',');
    if (!p) return;
    float x = atof(p + 1);
    p = strchr(p + 1, ',');
    if (!p) return;
    float y = atof(p + 1);
    p = strchr(p + 1, ',');
    int stable = p ? atoi(p + 1) : 1;      // typed by hand without s -> move
    // s = 2: manual move from the PC (arrow keys / teach) -> exact, no deadband
    float band = (stable == 2) ? 0.05f : DEADBAND_MM;
    if (stable && (fabs(x - targetX) > band || fabs(y - targetY) > band)) {
      setTarget(x, y);
    }
  } else if (cmd == 'N') {              // device taken away -> green off
    arrived = false;
    if (state[0] == 'A') state = "IDLE";
  } else if (cmd == 'H') {
    posA = posB = tgtA = tgtB = startA = startB = 0;
    targetX = targetY = 0;
    sendLine("OK,HOME");
  } else if (cmd == 'S') {
    tgtA = startA = posA; tgtB = startB = posB;
    stepsToMm(posA, posB, targetX, targetY);
    sendLine("OK,STOP");
  }
}

void pollSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (serialLen > 0) {
        serialBuf[serialLen] = 0;
        handleLine(serialBuf, false);
        serialLen = 0;
      }
    } else if (serialLen < (int)sizeof(serialBuf) - 1) {
      serialBuf[serialLen++] = c;
    }
  }
}

void pollUdp() {
  int n = Udp.parsePacket();
  if (n <= 0) return;
  char buf[64];
  int len = Udp.read(buf, sizeof(buf) - 1);
  if (len <= 0) return;
  buf[len] = 0;
  peerIp = Udp.remoteIP();
  peerPort = Udp.remotePort();
  char *nl = strpbrk(buf, "\r\n");
  if (nl) *nl = 0;
  handleLine(buf, true);
}

void startWifi() {
#if WIFI_MODE == 1
  WiFi.mode(WIFI_AP);
  WiFi.softAP(AP_SSID, AP_PASS);
  delay(200);
  Udp.begin(UDP_PORT);
  wifiOk = true;
  Serial.print("Wi-Fi network \"");
  Serial.print(AP_SSID);
  Serial.print("\" is up. Connect the Mac to it, then ESP_IP = \"");
  Serial.print(WiFi.softAPIP());
  Serial.println("\"");
#elif WIFI_MODE == 2
  WiFi.mode(WIFI_STA);
  WiFi.begin(STA_SSID, STA_PASS);
  Serial.print("Joining ");
  Serial.println(STA_SSID);
  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 15000) delay(250);
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("Wi-Fi FAILED -> USB only (check name/password, must be 2.4 GHz)");
    return;
  }
  Udp.begin(UDP_PORT);
  wifiOk = true;
  Serial.print("Wi-Fi OK. In smart_desk.py set ESP_IP = \"");
  Serial.print(WiFi.localIP());
  Serial.println("\"");
#endif
}

void setup() {
  pinMode(A_STEP, OUTPUT); pinMode(A_DIR, OUTPUT);
  pinMode(B_STEP, OUTPUT); pinMode(B_DIR, OUTPUT);
  pinMode(LED_GREEN, OUTPUT); pinMode(LED_YELLOW, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  buzzerWrite(false);

  Serial.begin(115200);
  delay(300);
  Serial.println("Smart Desk gantry (ESP32-S3). Carriage must be at home (0,0) now.");
  startWifi();
  Serial.println("Ready. Commands: T,x,y  H  S");
}

void loop() {
  serviceMotor(A_STEP, A_DIR, posA, tgtA, startA, lastStepA, lastDirA);
  serviceMotor(B_STEP, B_DIR, posB, tgtB, startB, lastStepB, lastDirB);

  unsigned long ms = millis();
  bool moving = (posA != tgtA) || (posB != tgtB);
  if (moving) {
    state = "MOVING";
    arrived = false;
  } else if (wasMoving) {
    state = "ARRIVED";
    arrived = true;
    beep(1);
  }
  wasMoving = moving;

  bool link = lastMsgMs != 0 && ms - lastMsgMs < 2000;
  digitalWrite(LED_YELLOW, moving ? HIGH : LOW);
  digitalWrite(LED_GREEN, arrived ? HIGH : LOW);
  serviceBuzzer(ms);

  pollSerial();
  if (wifiOk) pollUdp();

  if (ms - lastStatusMs >= 200) {
    lastStatusMs = ms;
    float x, y;
    stepsToMm(posA, posB, x, y);
    char xs[16], ys[16], out[64];
    fmt1(x, xs); fmt1(y, ys);
    snprintf(out, sizeof(out), "P,%s,%s,%s,%s", xs, ys, state, link ? "LINK" : "NOLINK");
    sendLine(out);
  }
}

/* ======================= CALIBRATION (do once) =======================
 Use the Python window keys (or type in the Serial Monitor), watching the carriage
 FROM ABOVE, like the camera sees it:

 1) Push the carriage to the corner that is TOP-LEFT in tile 6 (marker corner), press h.
 2) Press 2  (target 100,0)  -> carriage should move RIGHT only.
      moves up/down instead     -> set INVERT_B = true, re-upload, retry
      moves LEFT                -> flip both INVERT_A and INVERT_B
 3) Press 3  (target 0,100)  -> carriage should move DOWN (toward bottom of the image).
      moves UP                  -> set SWAP_AB = true
 4) Distance: from home press 2, measure how far it really moved (d mm):
      STEPS_PER_MM = STEPS_PER_MM * 100 / d
 5) Press 1 to go back home, 4 for the center.
 ===================================================================== */