
// Smart Desk - LIMITS TEST (ESP32-S3 + 2x A4988, CoreXY)
// Find the real travel of the gantry and test a square at the limits, safely.
//
// Serial Monitor: 115200 baud, line ending "Newline". Commands:
//   h            carriage is at home now (top-left corner) -> position = (0,0)
//   x 10         move 10 mm right   (x -10 = left)
//   y 10         move 10 mm down    (y -10 = up)
//   go 80 80     move to an exact position (mm)
//   pos          print where the carriage is
//   maxx         save the current X as the right limit
//   maxy         save the current Y as the bottom limit
//   max          drive ONE square at the limits (minus the safety margin)
//   square 50    drive one 50 mm square from the current position
//   margin 0     extra gap inside the limits (mm), default 0
//   speed 20000  time between steps in us (bigger = slower)
//   spm 2.75     steps per mm
//   s            STOP immediately (works during a move)
//   help         show this list
//
// HOW TO FIND THE LIMITS
//  1) Push the carriage into the top-left corner by hand, type h.
//  2) Type x 10 again and again (x 2 when close). Stop ~3 mm before the right end, type maxx.
//  3) Type go 0 0. Then y 10 again and again, stop ~3 mm before the bottom end, type maxy.
//  4) Type go 0 0, then max. Watch it drive the full square. Type s if anything looks wrong.
//  5) Copy the printed lines into smart_desk_esp32.ino and smart_desk.py.

// ---------- same settings as smart_desk_esp32.ino ----------
const int A_STEP = 4;
const int A_DIR  = 5;
const int B_STEP = 6;
const int B_DIR  = 7;
const int LED_YELLOW = 15;
const int LED_GREEN  = 16;
const int BUZZER_PIN = 17;

float STEPS_PER_MM = 2.75;
unsigned long CRUISE_INTERVAL_US = 40000;
const unsigned long START_INTERVAL_US = 60000;
const long RAMP_STEPS = 20;
bool INVERT_A = false;
bool INVERT_B = false;
bool SWAP_AB  = false;
// ------------------------------------------------------------

float maxX = 160.0, maxY = 160.0;   // limits (update with maxx / maxy)
float MARGIN = 0.0;     // no extra gap: the measured limits are already safe
bool stopRequested = false;

long posA = 0, posB = 0;
int lastDirA = -1, lastDirB = -1;
unsigned long lastStepA = 0, lastStepB = 0;
char buf[40];
int len = 0;

// ---------- CoreXY math ----------
void mmToSteps(float x, float y, long &a, long &b) {
  float am = x + y, bm = x - y;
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

float curX() { float x, y; stepsToMm(posA, posB, x, y); return x; }
float curY() { float x, y; stepsToMm(posA, posB, x, y); return y; }

void printPos() {
  Serial.print("   position: (");
  Serial.print(curX(), 1); Serial.print(", "); Serial.print(curY(), 1);
  Serial.println(") mm");
}

bool stepOne(int stepPin, int dirPin, long &pos, long tgt, long start, unsigned long &last, int &lastDir) {
  if (pos == tgt) return false;
  long done = labs(pos - start), left = labs(tgt - pos);
  long r = (done < left) ? done : left;
  unsigned long cruise = CRUISE_INTERVAL_US;
  unsigned long startI = (START_INTERVAL_US > cruise) ? START_INTERVAL_US : cruise;
  unsigned long interval = (r >= RAMP_STEPS) ? cruise : startI - (startI - cruise) * r / RAMP_STEPS;
  unsigned long now = micros();
  if (now - last < interval) return true;
  int dir = (tgt > pos) ? 1 : 0;
  if (dir != lastDir) { digitalWrite(dirPin, dir ? HIGH : LOW); delayMicroseconds(5); lastDir = dir; }
  digitalWrite(stepPin, HIGH); delayMicroseconds(3); digitalWrite(stepPin, LOW);
  pos += dir ? 1 : -1;
  last = now;
  return true;
}

void beep() { digitalWrite(BUZZER_PIN, HIGH); delay(100); digitalWrite(BUZZER_PIN, LOW); }

void checkStop();   // reads only the stop command while moving

// absolute move; returns false if stopped
bool moveTo(float x, float y) {
  long tA, tB;
  mmToSteps(x, y, tA, tB);
  long sA = posA, sB = posB;
  stopRequested = false;
  digitalWrite(LED_YELLOW, HIGH);
  digitalWrite(LED_GREEN, LOW);
  while (true) {
    bool ma = stepOne(A_STEP, A_DIR, posA, tA, sA, lastStepA, lastDirA);
    bool mb = stepOne(B_STEP, B_DIR, posB, tB, sB, lastStepB, lastDirB);
    if (!ma && !mb) break;
    checkStop();
    if (stopRequested) {
      digitalWrite(LED_YELLOW, LOW);
      Serial.println(">> STOPPED");
      printPos();
      return false;
    }
  }
  digitalWrite(LED_YELLOW, LOW);
  digitalWrite(LED_GREEN, HIGH);
  beep();
  return true;
}

bool moveBy(float dx, float dy) { return moveTo(curX() + dx, curY() + dy); }

// while moving: only a full line "s" stops; anything else is ignored until the move ends
void checkStop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (len > 0) {
        buf[len] = 0; len = 0;
        if ((buf[0] == 's' || buf[0] == 'S') && buf[1] == 0) stopRequested = true;
        else { Serial.print(">> busy moving, ignored: "); Serial.println(buf); }
      }
    } else if (len < (int)sizeof(buf) - 1) {
      buf[len++] = c;
    }
  }
}

void printResult() {
  Serial.println();
  Serial.println("---- copy into smart_desk_esp32.ino ----");
  Serial.print("const float TRAVEL_X_MM = "); Serial.print(maxX - MARGIN, 1); Serial.println(";");
  Serial.print("const float TRAVEL_Y_MM = "); Serial.print(maxY - MARGIN, 1); Serial.println(";");
  Serial.print("float STEPS_PER_MM = "); Serial.print(STEPS_PER_MM, 3); Serial.println(";");
  Serial.println("---- copy into smart_desk.py ----");
  Serial.print("GANTRY_TRAVEL_MM = ("); Serial.print(maxX - MARGIN, 1);
  Serial.print(", "); Serial.print(maxY - MARGIN, 1); Serial.println(")");
  Serial.println("----------------------------------------");
}

void help() {
  Serial.println("Commands: h | x <mm> | y <mm> | go <x> <y> | pos | maxx | maxy | max |");
  Serial.println("          square <mm> | margin <mm> | speed <us> | spm <val> | s (stop) | help");
}

void runMaxSquare() {
  float x0 = MARGIN, y0 = MARGIN, x1 = maxX - MARGIN, y1 = maxY - MARGIN;
  if (x1 <= x0 || y1 <= y0) { Serial.println(">> Limits too small, set maxx / maxy first"); return; }
  Serial.print(">> MAX SQUARE from ("); Serial.print(x0, 0); Serial.print(", "); Serial.print(y0, 0);
  Serial.print(") to ("); Serial.print(x1, 0); Serial.print(", "); Serial.print(y1, 0);
  Serial.println(")  - type s to stop");
  const char *names[5] = {"start corner", "RIGHT edge", "BOTTOM-RIGHT", "BOTTOM-LEFT", "back to start"};
  float xs[5] = {x0, x1, x1, x0, x0};
  float ys[5] = {y0, y0, y1, y1, y0};
  for (int i = 0; i < 5; i++) {
    Serial.print("   -> "); Serial.println(names[i]);
    if (!moveTo(xs[i], ys[i])) return;
    delay(500);
  }
  Serial.println(">> Max square done, no problems?");
  printResult();
}

void handle(char *cmd) {
  char *arg = strchr(cmd, ' ');
  if (arg) { *arg = 0; arg++; }
  if (!strcmp(cmd, "h")) {
    posA = posB = 0;
    Serial.println(">> HOME set: (0, 0)");
  } else if (!strcmp(cmd, "x") && arg) {
    moveBy(atof(arg), 0); printPos();
  } else if (!strcmp(cmd, "y") && arg) {
    moveBy(0, atof(arg)); printPos();
  } else if (!strcmp(cmd, "go") && arg) {
    char *a2 = strchr(arg, ' ');
    if (a2) { moveTo(atof(arg), atof(a2 + 1)); printPos(); }
  } else if (!strcmp(cmd, "pos")) {
    printPos();
  } else if (!strcmp(cmd, "maxx")) {
    maxX = curX(); Serial.print(">> right limit maxX = "); Serial.println(maxX, 1);
  } else if (!strcmp(cmd, "maxy")) {
    maxY = curY(); Serial.print(">> bottom limit maxY = "); Serial.println(maxY, 1);
  } else if (!strcmp(cmd, "max")) {
    runMaxSquare();
  } else if (!strcmp(cmd, "square")) {
    float d = arg ? atof(arg) : 50;
    float dx[4] = {d, 0, -d, 0}, dy[4] = {0, d, 0, -d};
    for (int i = 0; i < 4; i++) if (!moveBy(dx[i], dy[i])) break;
    printPos();
  } else if (!strcmp(cmd, "margin") && arg) {
    MARGIN = atof(arg); Serial.print(">> margin = "); Serial.println(MARGIN, 1);
  } else if (!strcmp(cmd, "speed") && arg) {
    CRUISE_INTERVAL_US = atol(arg); Serial.print(">> speed interval = "); Serial.println((float)CRUISE_INTERVAL_US, 0);
  } else if (!strcmp(cmd, "spm") && arg) {
    float x = curX(), y = curY();
    STEPS_PER_MM = atof(arg);
    mmToSteps(x, y, posA, posB);          // keep the same mm position
    Serial.print(">> STEPS_PER_MM = "); Serial.println(STEPS_PER_MM, 3);
  } else if (!strcmp(cmd, "s")) {
    Serial.println(">> (not moving)");
  } else {
    help();
  }
}

void setup() {
  pinMode(A_STEP, OUTPUT); pinMode(A_DIR, OUTPUT);
  pinMode(B_STEP, OUTPUT); pinMode(B_DIR, OUTPUT);
  pinMode(LED_YELLOW, OUTPUT); pinMode(LED_GREEN, OUTPUT); pinMode(BUZZER_PIN, OUTPUT);
  Serial.begin(115200);
  delay(500);
  Serial.println();
  Serial.println("=== LIMITS TEST ===");
  Serial.println("Push the carriage into the TOP-LEFT corner, then type h.");
  help();
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (len > 0) { buf[len] = 0; len = 0; handle(buf); }
    } else if (len < (int)sizeof(buf) - 1) {
      buf[len++] = c;
    }
  }
}
