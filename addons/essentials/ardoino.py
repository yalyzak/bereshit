
import asyncio
import threading
import time
from concurrent.futures import TimeoutError

from bleak import BleakClient, BleakScanner
from bereshit import Component


class pca9685(Component):
    DEVICE_NAME = "LILYGO-ESP32"
    CHARACTERISTIC_UUID = "abcd1234-1234-1234-1234-123456789abc"

    def __init__(self, servos=None):
        super().__init__()

        self._servos = servos if servos is not None else []
        self.client = None
        self.loop = asyncio.new_event_loop()
        self.connected = threading.Event()
        self._closing = False

        self.thread = threading.Thread(
            target=self._run_loop,
            daemon=True
        )
        self.thread.start()

        future = asyncio.run_coroutine_threadsafe(
            self._connect(),
            self.loop
        )

        try:
            future.result(timeout=20)
        except Exception:
            self.close()
            raise

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    async def _connect(self):
        device = await BleakScanner.find_device_by_name(
            self.DEVICE_NAME,
            timeout=10.0
        )

        if device is None:
            raise RuntimeError("Bluetooth device not found")

        self.client = BleakClient(device)
        await self.client.connect()

        print("Connected:", self.client.is_connected)
        self.connected.set()
        self.send("0,0")


    async def _send_async(self, packet):
        if self.client is None or not self.client.is_connected:
            return

        await self.client.write_gatt_char(
            self.CHARACTERISTIC_UUID,
            packet.encode("utf-8"),
            response=False
        )

    def send(self, packet):
        if self._closing or not self.connected.is_set():
            return
        asyncio.run_coroutine_threadsafe(
            self._send_async(packet),
            self.loop
        )

    def sendServo(self, board, servo, angle):
        if board is None or servo is None or angle is None:
            return

        angle = max(0, min(180, float(angle)))
        self.send(f"1,{board},{servo},{angle}")

    def setup_servo(self, servo):
        self.sendServo(
            servo.get_board(),
            servo.get_servo(),
            servo.degrees
        )

    def set_servo(self, servo, degrees):
        servo.degrees = degrees
        self.sendServo(
            servo.get_board(),
            servo.get_servo(),
            servo.degrees
        )

    def turn_servo(self, servo, degrees):
        servo.degrees += degrees
        self.sendServo(
            servo.get_board(),
            servo.get_servo(),
            servo.degrees
        )

    def Update(self, dt):

        for servo in self._servos:
            self.sendServo(
                servo.Servo.getBoardAddress(),
                servo.Servo.getServoNumber(),
                servo.Servo.getBias() + servo.ServoController.get_target_angle()
            )

    async def _disconnect(self):
        if self.client is not None and self.client.is_connected:
            await self.client.disconnect()

    def close(self):
        if self._closing:
            return

        self._closing = True
        self.connected.clear()

        if self.loop.is_running():
            future = asyncio.run_coroutine_threadsafe(
                self._disconnect(),
                self.loop
            )

            try:
                future.result(timeout=5)
            except (TimeoutError, Exception) as e:
                print("BLE disconnect error:", e)

            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=5)

        if not self.loop.is_running():
            self.loop.close()
