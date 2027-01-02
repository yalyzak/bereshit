import math

from bereshit import Core, Camera, GameObject, Component
from bereshit.addons.essentials import FPS_cam, CamController
from bereshit.bereshitCore import Vector3, BoxCollider, Rigidbody


class Debug(Component):
    def __init__(self, rb, mu, mass, size, w0):
        super(Debug, self).__init__()

        self.rb = rb
        self.mu = mu
        self.mass = mass
        self.w0 = w0
        self.g = 9.8

        self.inertia = mass * (size.x ** 2 + size.z ** 2) / 12
        self.radius = math.sqrt(size.x ** 2 + size.z ** 2) / 2

        self.expected_torque = mu * mass * self.g * self.radius
        self.expected_alpha = self.expected_torque / self.inertia
        self.expected_stop_time = w0 / self.expected_alpha

        self.elapsed = 0
        self.last_velocity = None
        self.total_torque = 0
        self.total_time = 0
        self.finished = False

    def PhysicsUpdate(self, dt):
        if self.finished:
            return

        velocity = self.rb.angular_velocity.y

        # Establish the initial measurement.
        if self.last_velocity is None:
            self.last_velocity = velocity
            self.initial_velocity = velocity
            return

        self.elapsed += dt

        alpha = (self.last_velocity - velocity) / dt
        torque = self.inertia * alpha

        expected_velocity = max(
            self.initial_velocity - self.expected_alpha * self.elapsed,
            0
        )

        if velocity > 0.01:
            self.total_torque += torque * dt
            self.total_time += dt

            print(
                f"Time: {self.elapsed:.4f}s | "
                f"Angular velocity: {velocity:.4f} rad/s | "
                f"Expected: {expected_velocity:.4f} rad/s | "
                f"Torque: {torque:.4f} Nm | "
                f"Expected torque: {self.expected_torque:.4f} Nm"
            )

        else:
            self.finished = True

            average_torque = (
                self.total_torque / self.total_time
                if self.total_time else 0
            )

            measured_mu = average_torque / (
                    self.mass * self.g * self.radius
            )

            error = abs(measured_mu - self.mu) / self.mu * 100

            print("\n========== ANGULAR FRICTION TEST ==========")
            print(f"Expected coefficient: {self.mu:.4f}")
            print(f"Measured coefficient: {measured_mu:.4f}")
            print(f"Expected torque:      {self.expected_torque:.4f} Nm")
            print(f"Measured torque:      {average_torque:.4f} Nm")
            print(f"Expected alpha:       {self.expected_alpha:.4f} rad/s²")
            print(f"Measured alpha:       {average_torque / self.inertia:.4f} rad/s²")
            print(f"Expected stop time:   {self.initial_velocity / self.expected_alpha:.4f}s")
            print(f"Actual stop time:     {self.elapsed:.4f}s")
            print(f"Error:                {error:.2f}%")
            print(f"Result: {'PASS' if error < 1 else 'FAIL'}")
            print("===========================================")

            self.parent.World.Exit()

        self.last_velocity = velocity


mu = 0.6
mass = 2
w0 = 30
size = Vector3(1, 1, 1)

cam = GameObject(
    position=Vector3(0, 3, -5)
).add_component(
    Camera(shading="material preview"),
    CamController(),
    FPS_cam()
)

rb = Rigidbody(
    mass=mass,
    angular_velocity=Vector3(0, w0, 0),
    Freeze_Rotation=Vector3(1, 0, 1),
    friction_coefficient=mu,
    restitution=0
)

obj = GameObject(
    position=Vector3(0, 0, 0),
    size=size
).add_component(
    BoxCollider(),
    rb,
    Debug(rb, mu, mass, size, w0)
)

floor = GameObject(
    size=Vector3(1000, 1, 1000),
    position=Vector3(0, -1, 0)
).add_component(
    BoxCollider(),
    Rigidbody(
        isKinematic=True,
        friction_coefficient=mu,
        restitution=0
    )
)

Core.run_max_speed(
    [floor, obj],
    tick=1 / 60,
    Render=False,
    MaxTime=30
)
