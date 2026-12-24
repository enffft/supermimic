"""Pure-PD Teacher control identity and audited proprioception coordinates."""

import torch

from supermimic.sugarv2.command_latent import (
    ACTION_GROUPS, ActionDecoder, CommandLatentTeacher, motor_coordinates, motion_bounds,
)
from supermimic.sugarv2.command_latent_cvae import CVAECommandLatentTeacher
from supermimic.sugarv2.dynamic_execution import motion_to_motor23

PD_CONTROL = "m1_motion23_pure_pd"
GRIPPER_CONTROL = "reference_jaw_early_connect"
POLICY_ACTION_CONTRACT = "m1_generator_stance_joint_offsets"
# stand_pose(0.43, 0.0) in tools/ball_collection/kinematics.py and HOME_ARM
# in scene.py, checked against the birth of all 800 training references.
DEFAULT_MOTION = (
    0., .9918836221701047, -1.814672152122678, 0.,
    0., .9918836221701047, -1.814672152122678, 0.,
    0., -.9918836221701047, 1.814672152122678, 0.,
    0., -.9918836221701047, 1.814672152122678, 0.,
    0., .8, -.4, .3, 0., 3.04, .05,
)
MOTION_LOWER = (
    -.50, .45, -2.801, -9., -.50, .45, -2.801, -9.,
    -.50, -2., .75, -9., -.50, -2., .75, -9.,
    -.65, .25, -2.9671, -.35, -.35, 2.60, 0.,
)
MOTION_UPPER = (
    .50, 1.65, -.70, 9., .50, 1.65, -.70, 9.,
    .50, -.45, 2.75, 9., .50, -.45, 2.75, 9.,
    .65, 3.14, -.08, 1.57, .35, 3.14, .05,
)
NORMALIZATION_SOURCE = "5629e87c2fc1ae84f23f7ba0966db4fd1cac0f30451400fa8c6eee4a21e3578a"
NORMALIZATION_CONTROL = "12c25ec5f2d105783038bf76dbb981cbcaf0aee14344bffd3223c6c922e1d1be"
PROPRIO_CENTER = (
    0.01378120668232441,
    -0.011830420233309269,
    -0.9988071918487549,
    0.06958639621734619,
    0.0009118809248320758,
    0.002360432641580701,
    0.0006116144359111786,
    0.0002764466335065663,
    0.0016868117963895202,
    0.01083802618086338,
    0.9307630062103271,
    -1.9404276609420776,
    -0.02259969152510166,
    0.9653851985931396,
    -1.9270755052566528,
    -0.004186420701444149,
    -1.0634891986846924,
    1.9040626287460327,
    0.0052099828608334064,
    -1.035595178604126,
    1.8798017501831055,
    0.00028513988945633173,
    -0.0005952431238256395,
    -0.0012651009019464254,
    -0.00043744861613959074,
    -0.001322988886386156,
    0.0012277161004021764,
    0.0002654757699929178,
    0.00014198373537510633,
    -2.4404836949543096e-05,
    -0.00010330498480470851,
    -0.0004506669065449387,
    0.0006760699325241148,
    0.845268964767456,
    0.6954807043075562,
    0.7572434544563293,
    0.6387090682983398,
    0.035781580954790115,
    1.2814253568649292,
    -0.7416478395462036,
    0.40543919801712036,
    -0.0173182375729084,
    3.04726505279541,
    0.000702365068718791,
    0.0009946627542376518,
    -0.0012138721067458391,
    0.0007372883846983314,
    -0.00034739685361273587,
    0.00018136399739887565,
    0.03582611307501793,
    -0.00010895424202317372,
)
PROPRIO_SCALE = (
    0.05246627703309059,
    0.022521847859025,
    0.009999999776482582,
    0.1465735286474228,
    0.03141830116510391,
    0.02939695492386818,
    0.09240718185901642,
    0.07275795191526413,
    0.19958356022834778,
    0.09595674276351929,
    0.06209758669137955,
    0.24708595871925354,
    0.09188985824584961,
    0.05364055559039116,
    0.24788416922092438,
    0.07658449560403824,
    0.11467558890581131,
    0.11818133294582367,
    0.07760220021009445,
    0.1153394803404808,
    0.125840425491333,
    0.31940001249313354,
    0.31235113739967346,
    0.5075546503067017,
    0.32034316658973694,
    0.30742424726486206,
    0.4822039306163788,
    0.22870446741580963,
    0.27840569615364075,
    0.45202985405921936,
    0.2269551157951355,
    0.2805173695087433,
    0.45827516913414,
    1.5737489461898804,
    1.618261694908142,
    1.537952184677124,
    1.600683569908142,
    0.07435588538646698,
    0.7324841022491455,
    0.5720577836036682,
    0.20328132808208466,
    0.010243956930935383,
    0.020991122350096703,
    0.16576333343982697,
    0.47086769342422485,
    0.41867345571517944,
    0.20267166197299957,
    0.0519210584461689,
    0.026250656694173813,
    0.011307654902338982,
    0.009999999776482582,
)


def policy_action_bounds(spec):
    lower, upper = motion_bounds(spec)
    default = lower.new_tensor(DEFAULT_MOTION)
    low = lower.new_tensor(MOTION_LOWER).maximum(lower)
    high = upper.new_tensor(MOTION_UPPER).minimum(upper)
    if not ((low <= default) & (default <= high)).all():
        raise ValueError("M1 generator stance is outside the calibrated actuators")
    return default, low, high


def new_pd_actor(spec, device, *, historical=False):
    center = spec.motor_center.new_tensor(PROPRIO_CENTER)
    scale = spec.motor_center.new_tensor(PROPRIO_SCALE)
    bounds = None if historical else policy_action_bounds(spec)
    decoder = ActionDecoder(spec, center, scale, policy_bounds=bounds)
    return CommandLatentTeacher(decoder, reference_birth=motor_coordinates(spec)[0]).to(device)


def new_cvae_actor(spec, device, *, historical=False):
    """Create the isolated CVAE Teacher with the audited action contract."""
    center = spec.motor_center.new_tensor(PROPRIO_CENTER)
    scale = spec.motor_center.new_tensor(PROPRIO_SCALE)
    bounds = None if historical else policy_action_bounds(spec)
    decoder = ActionDecoder(spec, center, scale, policy_bounds=bounds)
    return CVAECommandLatentTeacher(
        decoder, reference_birth=motor_coordinates(spec)[0]
    ).to(device)


def exploration_units(values, like):
    """Construct ordered SI exploration scales from four physical groups."""
    scale = like.new_empty(23)
    for channels, value in zip(ACTION_GROUPS.values(), values, strict=True):
        scale[list(channels)] = value
    return scale


def reference_gripper_motion(motion, bank, clip, frame, gate):
    return torch.cat((motion[..., :-1], bank.reference_jaw(clip, frame, gate)), dim=-1)


def explored_motor(actor, bank, raw, noise, clip, frame, gate, *, in_motion_units):
    if in_motion_units:
        motion = actor.decoder.motion(raw) + noise
    else:
        motion = actor.decoder.motion(raw + noise)
    motion = motion.clamp(actor.decoder.action_lower, actor.decoder.action_upper)
    motion = reference_gripper_motion(motion, bank, clip, frame, gate)
    return motion_to_motor23(motion, bank.execution_spec)
