import pygame
import serial
import time

current4 = 90
current5 = 90
current6 = 90

SMOOTH = 0.08   # smaller = slower smoother

arduino = serial.Serial('COM4', 115200)
time.sleep(2)

pygame.init()
pygame.joystick.init()
joystick = pygame.joystick.Joystick(0)
joystick.init()

dead_zone = 0.15

CENTER = 90
MAX_OFFSET = 45  # ±30°

def stick_to_angle(val):
    if abs(val) < dead_zone:
        return CENTER

    angle = int(CENTER + val * MAX_OFFSET)
    return max(45, min(135, angle))


print("Controller Connected")

while True:
    pygame.event.pump()

    left_y  = -joystick.get_axis(1)
    right_y = -joystick.get_axis(3)

    target4 = stick_to_angle(right_y)
    target5 = stick_to_angle(left_y)
    target6 = stick_to_angle(left_y)

    current4 += (target4 - current4) * SMOOTH
    current5 += (target5 - current5) * SMOOTH
    current6 += (target6 - current6) * SMOOTH

    servo4 = int(current4)
    servo5 = int(current5)
    servo6 = int(current6)
    data = f"{servo4} {servo5} {servo6}\n"
    arduino.write(data.encode())

    time.sleep(0.02)