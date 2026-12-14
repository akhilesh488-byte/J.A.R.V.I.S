#include <Servo.h>

/* ---------- STRICT ANGLE LIMITS (DO NOT EXCEED) ---------- */

const int eyeCenter = 90;
const int eyeLeft   = 70;
const int eyeRight  = 110;

const int lidOpen   = 90;
const int lidClose  = 40;

/* ---------- SERVOS ---------- */

Servo rightEye;   // pin 7
Servo leftEye;    // pin 9
Servo rightLid;   // pin 10
Servo leftLid;    // pin 8

Servo servo4;     // pin 4 (neck)
Servo servo5;     // pin 5 (neck)
Servo servo6;     // pin 6 (neck)

/* ---------- SMOOTH MOTION STATE ---------- */

const unsigned long stepDelay = 20;     // ms per 1-degree tick
const unsigned long thinkHoldMs = 400;  // ms to hold each side during 'T'
const int lidThink = 70;                // subtle squint during thinking (within [40..90])
const unsigned long blinkOpenWaitMs = 3000;   // ms to stay open between blinks
const unsigned long blinkCloseHoldMs = 1000;  // ms to stay closed during blink

unsigned long lastMove = 0;
unsigned long thinkHoldStart = 0;
unsigned long blinkTimerStart = 0;

int eyePos = eyeCenter;
int lidPos = lidClose;
int targetEye = eyeCenter;
int targetLid = lidClose;

enum EyeAnimState {
  STATE_IDLE = 0,
  STATE_ACT_OPEN,
  STATE_ACT_LEFT,
  STATE_ACT_RIGHT,
  STATE_ACT_CENTER,
  STATE_THINK_LEFT,
  STATE_THINK_HOLD_L,
  STATE_THINK_RIGHT,
  STATE_THINK_HOLD_R,
  STATE_THINK_CENTER
};

EyeAnimState animState = STATE_IDLE;

enum BlinkStage {
  BLINK_WAIT_OPEN = 0,
  BLINK_CLOSING,
  BLINK_HOLD_CLOSED,
  BLINK_OPENING
};

BlinkStage blinkStage = BLINK_WAIT_OPEN;
bool isAwake = false;

/* ---------- NON-BLOCKING SERIAL LINE BUFFER ---------- */

char serialBuf[48];
uint8_t serialIdx = 0;

void handleSerialLine(const char* line) {
  // Trim leading spaces
  while (*line == ' ' || *line == '\t') {
    line++;
  }
  if (*line == '\0') {
    return;
  }

  // Single-character eye state command ('C', 'A', 'T', 'R')
  if (line[1] == '\0' || line[1] == ' ' || line[1] == '\t') {
    char cmd = line[0];
    if (cmd >= 'a' && cmd <= 'z') {
      cmd = cmd - 'a' + 'A';
    }
    if (cmd == 'C') {
      isAwake = false;
      animState = STATE_IDLE;
      targetLid = lidClose;
      targetEye = eyeCenter;
      Serial.println(F("[UNO] CMD: C (Close)"));
      return;
    } else if (cmd == 'R') {
      isAwake = true;
      animState = STATE_IDLE;
      targetLid = lidOpen;
      targetEye = eyeCenter;
      blinkStage = BLINK_WAIT_OPEN;
      blinkTimerStart = millis();
      Serial.println(F("[UNO] CMD: R (Ready)"));
      return;
    } else if (cmd == 'A') {
      isAwake = true;
      animState = STATE_ACT_OPEN;
      targetLid = lidOpen;
      targetEye = eyeCenter;
      blinkStage = BLINK_WAIT_OPEN;
      Serial.println(F("[UNO] CMD: A (Boot Scan)"));
      return;
    } else if (cmd == 'T') {
      isAwake = true;
      animState = STATE_THINK_LEFT;
      targetLid = lidThink;
      targetEye = eyeLeft;
      blinkStage = BLINK_WAIT_OPEN;
      Serial.println(F("[UNO] CMD: T (Thinking)"));
      return;
    }
  }

  // Existing 3-integer PS4 neck control protocol: "s4 s5 s6"
  int s4 = 0, s5 = 0, s6 = 0;
  if (sscanf(line, "%d %d %d", &s4, &s5, &s6) == 3) {
    servo4.writeMicroseconds(s4);
    servo5.writeMicroseconds(s5);
    servo6.writeMicroseconds(s6);
  }
}

void pollSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r') {
      continue;
    }
    if (c == '\n') {
      serialBuf[serialIdx] = '\0';
      handleSerialLine(serialBuf);
      serialIdx = 0;
    } else if (serialIdx < sizeof(serialBuf) - 1) {
      serialBuf[serialIdx++] = c;
    } else {
      // Overflow guard: reset buffer
      serialIdx = 0;
    }
  }
}

void writeEyesClamped() {
  eyePos = constrain(eyePos, eyeLeft, eyeRight);
  lidPos = constrain(lidPos, lidClose, lidOpen);

  rightEye.write(eyePos);
  leftEye.write(eyePos);

  rightLid.write(lidPos);
  leftLid.write(180 - lidPos);  // Left eyelid remains inverted
}

void updateStateTransitions() {
  unsigned long now = millis();

  switch (animState) {
    case STATE_ACT_OPEN:
      if (lidPos == lidOpen) {
        animState = STATE_ACT_LEFT;
        targetEye = eyeLeft;
      }
      break;

    case STATE_ACT_LEFT:
      if (eyePos == eyeLeft) {
        animState = STATE_ACT_RIGHT;
        targetEye = eyeRight;
      }
      break;

    case STATE_ACT_RIGHT:
      if (eyePos == eyeRight) {
        animState = STATE_ACT_CENTER;
        targetEye = eyeCenter;
      }
      break;

    case STATE_ACT_CENTER:
      if (eyePos == eyeCenter) {
        animState = STATE_IDLE;
        blinkStage = BLINK_WAIT_OPEN;
        blinkTimerStart = now;
      }
      break;

    case STATE_THINK_LEFT:
      if (eyePos == eyeLeft) {
        thinkHoldStart = now;
        animState = STATE_THINK_HOLD_L;
      }
      break;

    case STATE_THINK_HOLD_L:
      if (now - thinkHoldStart >= thinkHoldMs) {
        animState = STATE_THINK_RIGHT;
        targetEye = eyeRight;
      }
      break;

    case STATE_THINK_RIGHT:
      if (eyePos == eyeRight) {
        thinkHoldStart = now;
        animState = STATE_THINK_HOLD_R;
      }
      break;

    case STATE_THINK_HOLD_R:
      if (now - thinkHoldStart >= thinkHoldMs) {
        animState = STATE_THINK_CENTER;
        targetEye = eyeCenter;
        targetLid = lidOpen;
      }
      break;

    case STATE_THINK_CENTER:
      if (eyePos == eyeCenter && lidPos == lidOpen) {
        animState = STATE_IDLE;
        blinkStage = BLINK_WAIT_OPEN;
        blinkTimerStart = now;
      }
      break;

    case STATE_IDLE:
    default:
      if (isAwake) {
        switch (blinkStage) {
          case BLINK_WAIT_OPEN:
            if (now - blinkTimerStart >= blinkOpenWaitMs) {
              targetLid = lidClose;
              blinkStage = BLINK_CLOSING;
            }
            break;

          case BLINK_CLOSING:
            if (lidPos == lidClose) {
              blinkTimerStart = now;
              blinkStage = BLINK_HOLD_CLOSED;
            }
            break;

          case BLINK_HOLD_CLOSED:
            if (now - blinkTimerStart >= blinkCloseHoldMs) {
              targetLid = lidOpen;
              blinkStage = BLINK_OPENING;
            }
            break;

          case BLINK_OPENING:
            if (lidPos == lidOpen) {
              blinkTimerStart = now;
              blinkStage = BLINK_WAIT_OPEN;
            }
            break;
        }
      }
      break;
  }
}

/* ---------- SETUP ---------- */

void setup() {
  Serial.begin(115200);

  rightEye.attach(7);
  leftEye.attach(9);
  rightLid.attach(10);
  leftLid.attach(8);

  servo4.attach(4);
  servo5.attach(5);
  servo6.attach(6);

  servo4.writeMicroseconds(1500);
  servo5.writeMicroseconds(1500);
  servo6.writeMicroseconds(1500);

  // Boot / Base state: eyes centered (90), eyelids closed (40)
  eyePos = eyeCenter;
  lidPos = lidClose;
  targetEye = eyeCenter;
  targetLid = lidClose;
  animState = STATE_IDLE;

  writeEyesClamped();
  Serial.println(F("[UNO] Boot ready (eyes closed)."));
}

/* ---------- LOOP (NON-BLOCKING) ---------- */

void loop() {
  pollSerial();

  unsigned long now = millis();
  if (now - lastMove >= stepDelay) {
    lastMove = now;

    // Step eyePos by 1 degree toward targetEye
    if (eyePos < targetEye) {
      eyePos++;
    } else if (eyePos > targetEye) {
      eyePos--;
    }

    // Step lidPos by 1 degree toward targetLid
    if (lidPos < targetLid) {
      lidPos++;
    } else if (lidPos > targetLid) {
      lidPos--;
    }

    writeEyesClamped();
    updateStateTransitions();
  }
}
