#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <Adafruit_BNO055.h>

Adafruit_PWMServoDriver board1 = Adafruit_PWMServoDriver();
Adafruit_BNO055 bno = Adafruit_BNO055(55, 0x28);

// j0 mapping
const int J0_PULSE_DEG90 = 145;
const int J0_PULSE_DEG0 = 350;
const int J0_PULSE_MIN = 130;
const int J0_PULSE_MAX = 400;

// j1 mapping
const int J1_PULSE_NEG90 = 110;
const int J1_PULSE_0 = 300;
const int J1_PULSE_POS90 = 495;
const int J1_PULSE_MIN = 100;
const int J1_PULSE_MAX = 510;

// j2 mapping
const int J2_PULSE_NEG90 = 145;
const int J2_PULSE_0 = 307;
const int J2_PULSE_POS90 = 510;
const int J2_PULSE_MIN = 110;
const int J2_PULSE_MAX = 512;

void setup() {
  Serial.begin(9600);
  while (!Serial);
  Serial.println("System Ready");
  board1.begin();
  board1.setPWMFreq(50);
  Serial.println("PWM Ready");
  Serial.println(bno.begin() ? "BNO Ready" : "BNO not found");
}

void loop() {
  if (Serial.available()) {
    String command = Serial.readStringUntil('\n');
    Serial.println(command);
    int channel, pulse;
    if (sscanf(command.c_str(), "j%d %d", &channel, &pulse) == 2 && channel >= 0 && channel < 16) {
      if (channel == 0) {
        pulse = constrain(pulse, J0_PULSE_MIN, J0_PULSE_MAX);
        Serial.print("j0 deg: ");
        Serial.println(map(pulse, J0_PULSE_DEG0, J0_PULSE_DEG90, 0, 90));
      }
      if (channel == 1) {
        pulse = constrain(pulse, J1_PULSE_MIN, J1_PULSE_MAX);
        Serial.print("j1 deg: ");
        Serial.println(pulse < J1_PULSE_0 ? map(pulse, J1_PULSE_NEG90, J1_PULSE_0, -90, 0)
                                          : map(pulse, J1_PULSE_0, J1_PULSE_POS90, 0, 90));
      }
      if (channel == 2) {
        pulse = constrain(pulse, J2_PULSE_MIN, J2_PULSE_MAX);
        Serial.print("j2 deg: ");
        Serial.println(pulse < J2_PULSE_0 ? map(pulse, J2_PULSE_NEG90, J2_PULSE_0, -90, 0)
                                          : map(pulse, J2_PULSE_0, J2_PULSE_POS90, 0, 90));
      }
      board1.setPWM(channel, 0, pulse);
      imu::Vector<3> e = bno.getVector(Adafruit_BNO055::VECTOR_EULER);
      Serial.print("BNO heading: ");
      Serial.print(e.x());
      Serial.print(" roll: ");
      Serial.print(e.z());
      Serial.print(" pitch: ");
      Serial.println(e.y());
    }
  }
}
