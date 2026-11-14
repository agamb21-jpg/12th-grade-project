#include <Arduino.h>
#include <AccelStepper.h>

// Motor pins
#define IN1 16
#define IN2 17
#define IN3 25
#define IN4 26

// Button pins
#define PULL_BUTTON 32
#define RELEASE_BUTTON 33

// Stepper motor
AccelStepper motor(
AccelStepper::HALF4WIRE,
IN1, IN3, IN2, IN4
);

const int MOTOR_SPEED = 500;

void setup() {

pinMode(PULL_BUTTON, INPUT_PULLUP);
pinMode(RELEASE_BUTTON, INPUT_PULLUP);

motor.setMaxSpeed(800);
motor.setSpeed(MOTOR_SPEED);
}

void loop() {

bool pull = digitalRead(PULL_BUTTON) == LOW;
bool release = digitalRead(RELEASE_BUTTON) == LOW;

if (pull && !release) {
motor.setSpeed(MOTOR_SPEED);
}

else if (release && !pull) {
motor.setSpeed(-MOTOR_SPEED);
}

else {
motor.setSpeed(0);
}

motor.runSpeed();
}