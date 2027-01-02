from bereshit import Core, Camera, GameObject, Component
from bereshit.addons.essentials import FPS_cam, CamController
from bereshit.bereshitCore import Vector3, BoxCollider, Rigidbody


class Debug(Component):
    def __init__(self, rb, mu, mass, v0):
        super(Debug, self).__init__()

        self.rb = rb
        self.mu = mu
        self.mass = mass
        self.v0 = v0
        self.g = 9.8

        self.elapsed = 0
        self.last_velocity = v0
        self.total_force = 0
        self.samples = 0
        self.finished = False

    def PhysicsUpdate(self, dt):
        if self.finished:
            return

        self.elapsed += dt

        velocity = self.rb.velocity.x
        expected_velocity = max(
            self.v0 - self.mu * self.g * self.elapsed, 0
        )

        acceleration = (velocity - self.last_velocity) / dt

        actual_force = -self.mass * acceleration
        expected_force = self.mu * self.mass * self.g

        actual_mu = actual_force / (self.mass * self.g)

        # Exclude the final partial braking step.
        if velocity > 0.01:
            self.total_force += actual_force
            self.samples += 1

            print(
                f"Time: {self.elapsed:.3f}s | "
                f"Velocity: {velocity:.3f} m/s | "
                f"Expected: {expected_velocity:.3f} m/s | "
                f"Force: {actual_force:.3f} N | "
                f"Expected force: {expected_force:.3f} N | "
                f"Mu: {actual_mu:.3f}"
            )

        else:
            self.finished = True

            average_force = (
                self.total_force / self.samples
                if self.samples else 0
            )

            average_mu = average_force / (self.mass * self.g)
            expected_time = self.v0 / (self.mu * self.g)

            error = abs(average_mu - self.mu) / self.mu * 100

            print("\n========== TEST RESULTS ==========")
            print(f"Expected coefficient: {self.mu:.4f}")
            print(f"Measured coefficient: {average_mu:.4f}")
            print(f"Expected force:       {expected_force:.4f} N")
            print(f"Measured force:       {average_force:.4f} N")
            print(f"Expected stop time:   {expected_time:.4f} s")
            print(f"Actual stop time:     {self.elapsed:.4f} s")
            print(f"Error:                {error:.2f}%")
            print(f"Result: {'PASS' if error < 1 else 'FAIL'}")
            print("==================================")
            self.parent.World.Exit()

        self.last_velocity = velocity


mu = 0.6
mass = 2
v0 = 10

cam = GameObject(
    position=Vector3(5, 2, -10)
).add_component(
    Camera(shading="material preview"),
    CamController(),
    FPS_cam()
)

rb = Rigidbody(
    mass=mass,
    velocity=Vector3(v0, 0, 0),
    Freeze_Rotation=Vector3(1, 1, 1),
    friction_coefficient=mu,
    restitution=0
)

obj = GameObject(
    position=Vector3(0, 0, 0)
).add_component(
    BoxCollider(),
    rb,
    Debug(rb, mu, mass, v0)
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
    tick=1 / 120,
    Render=False,
    MaxTime=30
)
