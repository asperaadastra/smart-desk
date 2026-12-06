// Smart Desk - CoreXY gantry controller (Arduino Uno R4 WiFi + 2x A4988 / HW-134A)
//
// Receives text commands over Wi-Fi (UDP port 4210) AND over USB serial (115200 baud):
//   T,x,y,s   target in gantry mm, s = 1 if the object is stable (move) / 0 (wait)
//   N         no object (heartbeat, do nothing)
//   H         "carriage is at home now" -> position = (0,0)
//   S         stop where you are
// Sends back 5x per second:   P,x,y,STATE,LINK     (STATE = IDLE / MOVING / ARRIVED)
//
// You can also type the same commands in the Serial Monitor (115200, Newline) to test.
//
// BEFORE POWER-ON: push the carriage by hand into the home corner (gantry 0,0).

#include <WiFiS3.h>

// ===================== SETTINGS =====================
#define USE_WIFI 0                       // 0 = USB cable only, 1 = also Wi-Fi
const char WIFI_SSID[] = "YOUR_HOTSPOT"; // 2.4 GHz WPA2 network (phone hotspot works)
const char WIFI_PASS[] = "YOUR_PASSWORD";
const unsigned int UDP_PORT = 4210;

// Motor A (left)  - tested by Chan
const int A_STEP = 2;
const int A_DIR  = 5;
// Motor B (right) - CHECK THESE against the real wiring
const int B_STEP = 3;
const int B_DIR  = 4;

const int LED_PIN    = LED_BUILTIN;     // on while moving
const int BUZZER_PIN = -1;              // set to the buzzer pin to beep on arrival, -1 = off

float STEPS_PER_MM = 5.0;               // CALIBRATE (see bottom of file)
const float TRAVEL_X_MM = 142.0;
const float TRAVEL_Y_MM = 142.0;
// Speed (bigger number = slower). Stepper motors are STRONGER at low speed.
const unsigned long CRUISE_INTERVAL_US = 10000;  // VERY SLOW: 25 steps per second (Chan's test was 333)
const unsigned long START_INTERVAL_US  = 10000;  // even slower when starting / stopping
const long RAMP_STEPS = 20;                      // steps used to speed up and slow down
const float DEADBAND_MM = 3.0;          // ignore target changes smaller than this

// Direction fixes (see calibration at the bottom of the file)
bool INVERT_A = false;
bool INVERT_B = false;
bool SWAP_AB  = false;
// ====================================================

WiFiUDP Udp;
bool wifiOk = false;
IPAddress peerIp;
uint16_t peerPort = 0;

long posA = 0, posB = 0, tgtA = 0, tgtB = 0;
long startA = 0, startB = 0;           // where the current move started (for the ramp)
int lastDirA = -1, lastDirB = -1;
unsigned long lastStepA = 0, lastStepB = 0;
float targetX = 0, targetY = 0;
bool wasMoving = false;
const char *state = "IDLE";
unsigned long lastMsgMs = 0, lastStatusMs = 0, lastUdpPollMs = 0;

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

void setTarget(float x, float y) {
  x = constrain(x, 0, TRAVEL_X_MM);
  y = constrain(y, 0, TRAVEL_Y_MM);
  targetX = x; targetY = y;
  mmToSteps(x, y, tgtA, tgtB);
  startA = posA; startB = posB;
}

// one non-blocking step for one motor if it's time
void serviceMotor(int stepPin, int dirPin, long &pos, long tgt, long start,
                  unsigned long &last, int &lastDir) {
  if (pos == tgt) return;
  // trapezoid ramp: slow near the start and the end of every move, fast in the middle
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

// ---------- messages ----------
// float -> "12.3" without relying on printf float support
void fmt1(float v, char *out) {
  long t = lround(v * 10);
  const char *sign = (t < 0) ? "-" : "";
  if (t < 0) t = -t;
  snprintf(out, 12, "%s%ld.%ld", sign, t / 10, t % 10);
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

void handleLine(char *line, const char *src) {
  while (*line == ' ') line++;
  if (*line == 0) return;
  lastMsgMs = millis();

  // echo everything that came over Wi-Fi so the Serial Monitor shows live traffic too
  if (src[0] == 'W') { Serial.print("RX wifi: "); Serial.println(line); }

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
    if (stable && (fabs(x - targetX) > DEADBAND_MM || fabs(y - targetY) > DEADBAND_MM)) {
      setTarget(x, y);
    }
  } else if (cmd == 'H') {
    posA = posB = tgtA = tgtB = startA = startB = 0;
    targetX = targetY = 0;
    sendLine("OK,HOME");
  } else if (cmd == 'S') {
    tgtA = startA = posA; tgtB = startB = posB;
    stepsToMm(posA, posB, targetX, targetY);
    sendLine("OK,STOP");
  }
  // 'N' = heartbeat, nothing to do
}

void pollSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (serialLen > 0) {
        serialBuf[serialLen] = 0;
        handleLine(serialBuf, "S");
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
  handleLine(buf, "W");
}

void beep() {
  if (BUZZER_PIN < 0) return;
  tone(BUZZER_PIN, 2000, 150);
}

void connectWifi() {
  if (WiFi.status() == WL_NO_MODULE) {
    Serial.println("WiFi module not found -> USB only");
    return;
  }
  Serial.print("Connecting to ");
  Serial.println(WIFI_SSID);
  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 20000) {
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    delay(3000);
  }
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi FAILED -> USB only (check SSID/password, must be 2.4 GHz)");
    return;
  }
  t0 = millis();
  while (WiFi.localIP() == IPAddress(0, 0, 0, 0) && millis() - t0 < 10000) delay(200);
  Udp.begin(UDP_PORT);
  wifiOk = true;
  Serial.print("WiFi OK. Put this in smart_desk.py -> ARDUINO_IP = \"");
  Serial.print(WiFi.localIP());
  Serial.println("\"");
}

void setup() {
  pinMode(A_STEP, OUTPUT); pinMode(A_DIR, OUTPUT);
  pinMode(B_STEP, OUTPUT); pinMode(B_DIR, OUTPUT);
  pinMode(LED_PIN, OUTPUT);
  if (BUZZER_PIN >= 0) pinMode(BUZZER_PIN, OUTPUT);

  Serial.begin(115200);
  unsigned long t0 = millis();
  while (!Serial && millis() - t0 < 2000) {}
  Serial.println("Smart Desk gantry. Carriage must be at home (0,0) now.");
#if USE_WIFI
  connectWifi();
#endif
  Serial.println("Ready. Commands: T,x,y  H  S");
}

void loop() {
  serviceMotor(A_STEP, A_DIR, posA, tgtA, startA, lastStepA, lastDirA);
  serviceMotor(B_STEP, B_DIR, posB, tgtB, startB, lastStepB, lastDirB);

  bool moving = (posA != tgtA) || (posB != tgtB);
  if (moving) {
    state = "MOVING";
  } else if (wasMoving) {
    state = "ARRIVED";
    beep();
  }
  wasMoving = moving;
  digitalWrite(LED_PIN, moving ? HIGH : LOW);

  pollSerial();
  unsigned long ms = millis();
  if (wifiOk && ms - lastUdpPollMs >= 20) {   // Wi-Fi calls are slow, don't do them every loop
    lastUdpPollMs = ms;
    pollUdp();
  }

  if (ms - lastStatusMs >= 200) {
    lastStatusMs = ms;
    float x, y;
    stepsToMm(posA, posB, x, y);
    bool link = lastMsgMs != 0 && ms - lastMsgMs < 2000;
    char xs[12], ys[12], out[64];
    fmt1(x, xs); fmt1(y, ys);
    snprintf(out, sizeof(out), "P,%s,%s,%s,%s", xs, ys, state, link ? "LINK" : "NOLINK");
    sendLine(out);
  }
}

/* ======================= CALIBRATION (do once) =======================
 Use the Python window keys (or type in the Serial Monitor), watching the carriage
 FROM ABOVE, like the camera sees it:

 1) Push the carriage to the corner that is TOP-LEFT of the purple box in tile 6,
    power on (or press h).
 2) Press 2  (target 100,0)  -> carriage should move RIGHT only.
      moves up/down instead     -> set INVERT_B = true, re-upload, retry
      moves LEFT                -> flip both INVERT_A and INVERT_B
 3) Press 3  (target 0,100)  -> carriage should move DOWN (toward bottom of the image).
      moves UP                  -> set SWAP_AB = true
 4) Distance: from home press 2, measure how far it really moved (d mm):
      STEPS_PER_MM = STEPS_PER_MM * 100 / d
 5) Press 1 to go back home, 4 for the center.
 ===================================================================== */