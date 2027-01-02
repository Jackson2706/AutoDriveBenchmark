
"""Generate the AutoDriveBenchmark UAV navigation world."""
import os

from pathlib import Path
import xml.etree.ElementTree as ET

current_path = os.path.relpath(__name__)
ROOT = Path(__file__).resolve().parents[3]

PX4_WORLD = (
    ROOT
    / "dependencies/PX4-Autopilot"
    / "Tools/simulation/gz/worlds/default.sdf"
)

OUTPUT_WORLD = ROOT / "assets/uav/worlds/x500_nav.sdf"

WORLD_NAME = "x500_nav"
CONTACT_TOPIC = "/adb/contacts"
GUI_VISIBILITY_FLAGS = "2"


def set_text(parent, tag, value):
    """Create or update an XML element."""

    element = parent.find(tag)

    if element is None:
        element = ET.SubElement(parent, tag)

    element.text = str(value)

    return element


def configure_world(world):
    """Configure the benchmark world."""

    world.set("name", WORLD_NAME)

    physics = world.find("physics")

    if physics is None:
        raise ValueError(
            f"File: {current_path}: ", 
            "PX4 world has no physics configuration."
        )

    set_text(physics, "max_step_size", 0.004)
    set_text(physics, "real_time_factor", 1.0)
    set_text(physics, "real_time_update_rate", 250)


def configure_coordinates(world):
    """Configure the benchmark geographic coordinates."""

    coordinates = world.find("spherical_coordinates")

    if coordinates is None:
        raise ValueError("PX4 world has no spherical coordinates")

    set_text(coordinates, "latitude_deg", 37.0)
    set_text(coordinates, "longitude_deg", -4.5)


def configure_contacts(world):
    """Add ground collision reporting."""

    link = world.find("./model[@name='ground_plane']/link")

    if link is None:
        raise ValueError(
            f"File: {current_path}: ", 
            "Ground plane link not found"
        )

    collision = link.find("collision")

    if collision is None:
        raise ValueError(
            f"File: {current_path}: ", 
            "Ground plane collision not found"
        )

    sensor = ET.SubElement(
        link,
        "sensor",
        {"name": "contact", "type": "contact"},
    )

    set_text(sensor, "always_on", 1)
    set_text(sensor, "update_rate", 250)

    contact = ET.SubElement(sensor, "contact")

    set_text(contact, "collision", collision.attrib["name"])
    set_text(contact, "topic", CONTACT_TOPIC)

    plugin_name = "gz::sim::systems::Contact"

    if not any(
        p.get("name") == plugin_name
        for p in world.findall("plugin")
    ):
        ET.SubElement(
            world,
            "plugin",
            {
                "filename": "gz-sim-contact-system",
                "name": plugin_name,
            },
        )


def add_visual_model(world, name, pose, size, color):
    """Add a GUI-only object without collision geometry."""

    model = ET.SubElement(world, "model", {"name": name})

    set_text(model, "static", "true")
    set_text(model, "pose", pose)

    link = ET.SubElement(model, "link", {"name": "link"})

    visual = ET.SubElement(
        link, "visual", {"name": "visual"}
    )

    set_text(visual, "cast_shadows", "false")
    set_text(
        visual,
        "visibility_flags",
        GUI_VISIBILITY_FLAGS,
    )

    geometry = ET.SubElement(visual, "geometry")
    box = ET.SubElement(geometry, "box")

    set_text(box, "size", size)

    material = ET.SubElement(visual, "material")

    set_text(material, "ambient", color)
    set_text(material, "diffuse", color)


def add_arena_markers(world):
    """Add visual markers for a 30 x 30 m arena."""

    corners = [
        (-15, -15),
        (-15, 15),
        (15, -15),
        (15, 15),
    ]

    for index, (x, y) in enumerate(corners):
        add_visual_model(
            world=world,
            name=f"arena_corner_{index}",
            pose=f"{x} {y} 0.5 0 0 0",
            size="0.1 0.1 1.0",
            color="1 1 0 1",
        )


def add_goal_marker(world):
    """Add the visual navigation destination."""

    add_visual_model(
        world=world,
        name="goal_marker",
        pose="0 0 2.5 0 0 0",
        size="0.3 0.3 0.3",
        color="0 1 0 1",
    )


def generate_world(
    source=PX4_WORLD,
    output=OUTPUT_WORLD,
):
    """Generate the benchmark SDF from the PX4 default world."""

    source = Path(source)
    output = Path(output)

    if not source.is_file():
        raise FileNotFoundError(source)

    if output.exists():
        raise FileExistsError(
            f"File: {current_path}: ", 
            f"Refusing to overwrite existing world: {output}"
        )

    tree = ET.parse(source)
    world = tree.getroot().find("world")

    if world is None:
        raise ValueError(
            f"File: {current_path}: ", 
            "Invalid PX4 world file"
        )

    configure_world(world)
    configure_coordinates(world)
    configure_contacts(world)

    add_arena_markers(world)
    add_goal_marker(world)

    output.parent.mkdir(parents=True, exist_ok=True)

    ET.indent(tree, space="  ")

    tree.write(
        output,
        encoding="utf-8",
        xml_declaration=True,
    )

    return output

def ensure_world(world_path=OUTPUT_WORLD):
    """Generate the default benchmark world if it is missing."""

    world_path = Path(world_path).resolve()

    if world_path.is_file():
        return world_path

    if world_path != OUTPUT_WORLD.resolve():
        raise FileNotFoundError(world_path)

    return generate_world(output=world_path)


if __name__ == "__main__":
    path = generate_world()
    print(f"Generated world: {path}")
