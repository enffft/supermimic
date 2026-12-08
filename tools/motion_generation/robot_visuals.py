"""Fix M1 visual attachment origins when loading the URDF outside Isaac Gym."""

from xml.etree import ElementTree as ET

from .m1_kinematics import DEFAULT_URDF_PATH


def visual_urdf_xml(urdf_path=DEFAULT_URDF_PATH):
    """Apply the Isaac Gym visual-attachment correction in memory.

    The checked-in M1 leg URDF intentionally carries ``rpy=-pi/2`` on the
    ``zg_m1`` visual meshes because Isaac Gym loads this asset with
    ``flip_visual_attachments=True``.  yourdfpy/Viser do not perform that
    Isaac-specific flip, so the raw mesh is otherwise rotated onto its side
    while the collision geometry remains upright.  The source URDF is never
    edited: only the in-memory Web viewer copy changes those 17 M1 visuals to
    the collision-frame orientation. Piper visuals are already in the correct
    frame and are left unchanged.
    """
    root = ET.parse(urdf_path).getroot()
    corrected = 0
    for visual in root.findall(".//visual"):
        mesh = visual.find("./geometry/mesh")
        if mesh is None or "meshes/zg_m1/" not in mesh.attrib.get("filename", ""):
            continue
        origin = visual.find("origin")
        if origin is None:
            origin = ET.SubElement(visual, "origin")
        if origin.attrib.get("rpy", "0 0 0") != "0 0 0":
            origin.set("rpy", "0 0 0")
            corrected += 1
    return ET.tostring(root, encoding="unicode"), corrected
