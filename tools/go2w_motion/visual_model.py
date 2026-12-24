"""Attach the Go2W MJCF appearance meshes to the motion bank's playback model."""

from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco

from . import MODEL


def _asset_paths(root, xml_path):
    meshdir = root.find("compiler").get("meshdir", "")
    for mesh in root.findall("./asset/mesh"):
        file = Path(mesh.attrib["file"])
        mesh.set("name", mesh.get("name", file.stem))
        mesh.set("file", str((xml_path.parent / meshdir / file).resolve()))


def load_visual_model(visual_xml):
    """Use the bank's original body and joint frames with vendor appearance meshes."""
    scene = ET.parse(MODEL).getroot()
    visual_xml = Path(visual_xml).resolve()
    source = ET.parse(visual_xml).getroot()
    _asset_paths(scene, MODEL)
    _asset_paths(source, visual_xml)
    scene.find("compiler").attrib.pop("meshdir", None)

    assets = scene.find("asset")
    existing_meshes = {mesh.attrib["name"] for mesh in assets.findall("mesh")}
    existing_materials = {material.attrib["name"] for material in assets.findall("material")}
    for mesh in source.findall("./asset/mesh"):
        if mesh.attrib["name"] not in existing_meshes:
            assets.append(deepcopy(mesh))
    for material in source.findall("./asset/material"):
        if material.attrib["name"] not in existing_materials:
            assets.append(deepcopy(material))

    source_bodies = {body.attrib["name"]: body for body in source.findall(".//body")}
    for body in scene.findall(".//body"):
        name = body.attrib["name"].removeprefix("robot/")
        original = source_bodies.get("base_link" if name == "base" else name)
        if original is None:
            raise ValueError(f"Missing Go2W visual body {name}")
        meshes = original.findall("geom[@class='visual'][@mesh]")
        if not meshes:
            raise ValueError(f"Missing Go2W appearance meshes for {name}")
        for geom in body.findall("geom"):
            if geom.get("group") == "2":
                body.remove(geom)
            else:
                geom.set("group", "3")
        for mesh in meshes:
            geom = deepcopy(mesh)
            geom.attrib.pop("class", None)
            geom.attrib.update(type="mesh", group="2", contype="0", conaffinity="0", mass="0")
            body.append(geom)

    ET.SubElement(assets, "texture", type="skybox", builtin="gradient",
                  rgb1=".90 .94 .98", rgb2=".79 .85 .91", width="128", height="128")
    ET.SubElement(assets, "texture", name="playback_floor", type="2d", builtin="checker",
                  rgb1=".87 .91 .95", rgb2=".79 .85 .91", width="128", height="128")
    ET.SubElement(assets, "material", name="playback_floor", texture="playback_floor",
                  texrepeat="3 3", texuniform="true", reflectance="0")
    world = scene.find("worldbody")
    world.find("geom[@name='floor']").set("material", "playback_floor")
    sun = world.find("light[@name='sun']")
    sun.attrib.update(pos="-1 -1 3", dir=".32 .32 -1", diffuse=".62 .62 .62",
                      specular=".16 .16 .16", castshadow="true")
    visual = ET.SubElement(scene, "visual")
    ET.SubElement(visual, "headlight", ambient=".44 .44 .44", diffuse=".48 .48 .48",
                  specular=".10 .10 .10")
    return mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
