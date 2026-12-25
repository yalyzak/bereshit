import time

import serial

from bereshit import Component

class pca9685(Component):
    def __init__(self, port="COM4", baudrate=115200, servos=[]):
        super(pca9685, self).__init__()
        self.ser = serial.Serial(port, baudrate)
        self._servos = servos
        time.sleep(2)  # Wait for Arduino reset

    def setup_servo(self, servo):
        self.send(servo.get_board(), servo.get_servo(), servo.degrees)

    def set_servo(self, servo, degrees):
        servo.degrees = degrees
        self.send(servo.get_board(), servo.get_servo(), servo.degrees)

    def turn_servo(self, servo, degrees):
        servo.degrees += degrees
        self.send(servo.get_board(), servo.get_servo(), servo.degrees)

    def send(self, board, servo, angle):
        if angle is None:
            return
        if servo is None:
            return
        if board is None:
            return

        angle = max(0, min(180, int(angle)))

        packet = f"{board},{servo},{angle}\n"
        self.ser.write(packet.encode("utf-8"))

    def close(self):
        self.ser.close()

    def Update(self, dt):
        for servo in self._servos:
            self.send(servo.Servo.getBoardAddress(), servo.Servo.getServoNumber(), servo.ServoController.b() + servo.Servo.getBias())
