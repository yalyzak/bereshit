from bereshit import Core, Camera, GameObject
from bereshit.addons.essentials import FPS_cam, CamController
from bereshit.bereshitCore import Vector3, BoxCollider, Rigidbody

cam = GameObject(
    position=Vector3(0, 2, -4)
).add_component(Camera(shading="material preview"), CamController(), FPS_cam())

floor = GameObject(
    size=Vector3(20, 1, 20),
    position=Vector3(0, -0.5, 0)
).add_component(BoxCollider(), Rigidbody(isKinematic=True))

objects = [cam, floor]


def create_stack(x, z, count, gap=0.1):
    for i in range(count):
        obj = GameObject(
            size=Vector3(1, 1, 1),
            position=Vector3(x, 0.5 + i * (1 + gap), z)
        ).add_component(
            BoxCollider(),
            Rigidbody()
        )

        objects.append(obj)


# create_stack(-4, 0, 4)
create_stack(0, 0, 1)
# create_stack(4, 0, 20)

Core.run_max_speed(objects, tick=1/120, physics_epochs=20)