"""Shared differentiable quadruped locomotion rewards in real and imagined states."""
import torch


def gait_terms(state, pose, command, field, contact, terrain_type, settings):
    centers, velocity = field.feet(state, pose)
    clearance = centers[:, :, 2] - .022 - field.sample(centers[:, :, :2])
    speed = velocity[:, :, :2].square().sum(-1).add(1e-8).sqrt()
    command_speed = (command[:, :2].square().sum(-1) +
                     (.25*command[:, 2]).square()+1e-8).sqrt()
    moving = ((command_speed-.02)/.10).clamp(0.,1.)
    swing = 1.-contact
    target = settings["clearance_m"]
    deficit = (target-clearance).clamp_min(0.)
    # Five centimetres is the minimum rewarded swing clearance. The plateau
    # permits higher steps during actual obstacle traversal.
    clearance_reward = torch.exp(-(deficit/settings["clearance_sigma"]).square())
    swing_speed = torch.tanh(speed/.35)
    easy = torch.ones_like(moving) if terrain_type is None else (
        (terrain_type==0)|(terrain_type==4)|(terrain_type==5)).float()
    flat = torch.ones_like(moving) if terrain_type is None else (terrain_type==0).float()
    pair = .5*((contact[:,0]-contact[:,3]).square()+(contact[:,1]-contact[:,2]).square())
    support = ((contact.sum(-1)-2.)/2.).square()
    lateral = (command[:,1].abs()>1e-6).float()
    lateral_error = (state[:,5]-command[:,1])/.05
    lateral_loss = torch.where(lateral_error.abs()<=1.,.5*lateral_error.square(),lateral_error.abs()-.5)
    return {
        "feet_clearance": moving*(swing*swing_speed*clearance_reward).mean(-1),
        "diagonal_gait": moving*easy*(pair+support),
        "feet_slip": (contact*speed.square()).mean(-1),
        "excessive_lift": moving*flat*(swing*((clearance-.12).clamp_min(0.)/.05).square()).mean(-1),
        "lateral_precision": lateral*lateral_loss,
        "vertical_stability": state[:,6].square(),
        "roll_pitch_rate": state[:,7:9].square().sum(-1),
    }
