"""Calibrated M1/Piper-X assembly overlaps from the source collision audit."""

# These are measured assembly overlaps, not distance-based exemptions. The
# first is the Piper wrist housing crossing its fixed wrist-spacer link; it is
# invariant over joint 6's legal range. The second is the closed, fixed finger
# pair. All other non-parent pairs remain enabled.
CALIBRATED_ALLOWED_OVERLAP_LINK_PAIRS = frozenset({
    tuple(sorted(("piper_x_link5", "piper_x_gripper_base"))),
    tuple(sorted(("piper_x_link7", "piper_x_link8"))),
})

# Direct parent-child pairs are not blanket-exempted. These are the only
# parent pairs whose actual URDF collision solids overlap at the nominal
# assembled pose and were calibrated as mating joint/tool housings. Other
# adjacent pairs (including Base↔Piper mount, Base↔leg mounts, hip↔knee, and
# knee↔wheel) remain collision candidates through their full joint motion.
CALIBRATED_PARENT_OVERLAP_LINK_PAIRS = frozenset(
    tuple(sorted((leg + "_ABAD_LINK", leg + "_HIP_LINK")))
    for leg in ("FAR", "FBL", "RAR", "RBL")
) | frozenset({
    tuple(sorted(("piper_x_link2", "piper_x_link3"))),
    tuple(sorted(("piper_x_link6", "piper_x_gripper_base"))),
    tuple(sorted(("piper_x_gripper_base", "piper_x_link7"))),
    tuple(sorted(("piper_x_gripper_base", "piper_x_link8"))),
})
