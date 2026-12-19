"""Native Go2 MJLab task for the V8 structured Blind learner."""
from copy import deepcopy

import torch
from mjlab.envs import mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from go2_supermimic.robot.go2 import get_go2_robot_cfg, get_spec, GO2_ACTION_SCALE, GO2_HIP_ACTUATOR_CFG, GO2_KNEE_ACTUATOR_CFG
from go2w_supermimic.core.collision import illegal_nonwheel_contact
from go2w_supermimic.core.mixed_commands import MixedVelocityCommandCfg
from go2w_supermimic.core.stair_curriculum import curriculum
from go2w_supermimic.env.terrain import CourseCfg, precision_timeout, bidirectional_exit

LEGS=('FL','FR','RL','RR')
JOINTS=tuple(f'{leg}_{joint}_joint' for leg in LEGS for joint in ('hip','thigh','calf'))
FEET=tuple(f'{leg}_foot_collision' for leg in LEGS)
DEFAULT_Q=(.1,.9,-1.8,-.1,.9,-1.8)*2
DT=.02
DECIMATION=4


def make_cfg(args, precision, play=False):
    cfg=make_velocity_env_cfg()
    cfg.scene.entities={'robot':deepcopy(get_go2_robot_cfg())}
    cfg.scene.num_envs=args.num_envs
    cfg.seed=args.seed
    cfg.auto_reset=False
    cfg.episode_length_s=35.
    cfg.sim.nconmax=128
    cfg.sim.njmax=512
    cfg.sim.mujoco.cone='elliptic'
    cfg.sim.mujoco.impratio=10
    cfg.sim.mujoco.ccd_iterations=50
    cfg.viewer.body_name='base'
    cfg.viewer.distance=2.
    cfg.scene.terrain.terrain_type='generator'
    cfg.scene.terrain.max_init_terrain_level=0
    heights=precision['course']
    kinds=('flat','up','down','platform','slope','rubble')
    courses={}
    for kind,weight in zip(kinds,(.15,.30,.15,.10,.10,.20)):
        table=heights['stair_heights_m'] if kind in ('up','down') else heights['platform_heights_m'] if kind=='platform' else heights['rough_heights_m']
        courses[kind]=CourseCfg(kind=kind,proportion=weight,bidirectional=True,
                                stair_tread=.30,difficulty_steps=5,step_heights=tuple(table),
                                active_levels=1 if kind=='flat' else len(table))
    cfg.scene.terrain.terrain_generator=TerrainGeneratorCfg(
        seed=args.seed,size=(16.,16.),num_rows=6,curriculum=True,color_scheme='none',
        sub_terrains=courses)
    leg_cfg=SceneEntityCfg('robot',joint_names=JOINTS,preserve_order=True)
    cfg.actions={'joint_pos':JointPositionActionCfg(entity_name='robot',actuator_names=JOINTS,
                    scale=dict(GO2_ACTION_SCALE),use_default_offset=True)}
    terms={
        'base_ang_vel':ObservationTermCfg(func=mdp.base_ang_vel,noise=UniformNoiseCfg(n_min=-.2,n_max=.2)),
        'projected_gravity':ObservationTermCfg(func=mdp.projected_gravity,noise=UniformNoiseCfg(n_min=-.05,n_max=.05)),
        'joint_pos':ObservationTermCfg(func=mdp.joint_pos_rel,params={'asset_cfg':leg_cfg,'biased':True},
                                       noise=UniformNoiseCfg(n_min=-.01,n_max=.01)),
        'joint_vel':ObservationTermCfg(func=mdp.joint_vel_rel,params={'asset_cfg':leg_cfg},scale=.05,
                                       noise=UniformNoiseCfg(n_min=-1.5,n_max=1.5)),
        'actions':ObservationTermCfg(func=mdp.last_action),
        'command':ObservationTermCfg(func=mdp.generated_commands,params={'command_name':'twist'}),
    }
    cfg.observations={'actor':ObservationGroupCfg(terms=terms,concatenate_terms=True,
                         enable_corruption=not play,history_length=args.history)}
    # Record actual foot geom contacts, and all remaining active collision
    # geoms separately. A calf strike is never labelled as a foot contact.
    other=tuple(g.name for g in get_spec().geoms if (g.contype or g.conaffinity) and g.name not in FEET)
    if '' in other:
        raise ValueError('Every active non-foot geom must have a stable name')
    ground=ContactMatch(mode='body',pattern='terrain')
    cfg.scene.sensors=(
        ContactSensorCfg(name='foot_ground_contact',primary=ContactMatch(mode='geom',pattern=FEET,entity='robot'),
                         secondary=ground,fields=('found','force'),reduce='netforce',num_slots=1),
        ContactSensorCfg(name='nonwheel_ground_contact',primary=ContactMatch(mode='geom',pattern=other,entity='robot'),
                         secondary=ground,fields=('found','force'),reduce='netforce',num_slots=1,
                         history_length=cfg.decimation),
    )
    cfg.events.pop('push_robot',None)
    cfg.events['reset_base'].params['pose_range'].update(x=(-.1,.1),y=(-.1,.1),yaw=(-.08,.08))
    cfg.events['foot_friction'].params['asset_cfg'].geom_names=FEET
    cfg.events['base_com'].params['asset_cfg'].body_names=('base',)
    cfg.events['encoder_bias'].params['asset_cfg']=leg_cfg
    if play:
        for name in ('foot_friction','base_com','encoder_bias'):
            cfg.events.pop(name,None)
    command=cfg.commands['twist']
    command.heading_command=False
    command.ranges.heading=None
    command.rel_heading_envs=0.
    command.rel_world_envs=0.
    command.rel_forward_envs=0.
    command.rel_standing_envs=.10
    settings=dict(precision['commands'])
    settings['stair_heights_m']=heights['stair_heights_m']
    settings['platform_heights_m']=heights['platform_heights_m']
    command.ranges.lin_vel_x=tuple(settings['ranges']['vx'])
    command.ranges.lin_vel_y=tuple(settings['ranges']['vy'])
    command.ranges.ang_vel_z=tuple(settings['ranges']['wz'])
    cfg.commands['twist']=MixedVelocityCommandCfg(**vars(command),hold_stair_command=True,
                                    precision_command_settings=settings,traversal_kinds=('up','down','platform'))
    cfg.rewards={}  # Shared real/imagination reward is computed at the refreshed endpoint.
    cfg.curriculum={} if play else {'course':CurriculumTermCfg(func=curriculum)}
    cfg.terminations.pop('out_of_terrain_bounds',None)
    cfg.terminations['course_exit']=TerminationTermCfg(func=bidirectional_exit,time_out=True)
    cfg.terminations['time_out']=TerminationTermCfg(func=precision_timeout,time_out=True)
    collision=precision['collision']
    cfg.terminations['illegal_nonwheel_contact']=TerminationTermCfg(func=illegal_nonwheel_contact,
        params=dict(light_force_threshold=collision['light_force_threshold_n'],
                    severe_force_threshold=collision['severe_force_threshold_n'],
                    terminate_on_severe=True,terminate_on_light=False))
    return cfg


class Go2Bridge:
    def __init__(self, env, field):
        self.env,self.field=env,field
        self.robot=env.scene['robot']
        self.legs,_=self.robot.find_joints(JOINTS,preserve_order=True)
        term=env.action_manager.get_term('joint_pos')
        names=list(term.target_names)
        self.to_env=[JOINTS.index(name) for name in names]
        self.to_canonical=[names.index(name) for name in JOINTS]
        if len(self.legs)!=12 or self.to_env!=list(range(12)):
            raise ValueError('Expected canonical Go2 FL FR RL RR action contract')
        geoms,_=self.robot.find_geoms(FEET,preserve_order=True)
        self.geoms=self.robot.indexing.geom_ids[geoms]
        base,_=self.robot.find_bodies('base')
        self.base=self.robot.indexing.body_ids[base[0]]
        self.nominal_com=torch.as_tensor(get_spec().body('base').ipos.copy(),device=env.device,dtype=torch.float32)
        sensor=env.scene['foot_ground_contact']
        sensor_names=[name.split('/')[-1] for name in sensor.primary_names]
        self.contact_order=[sensor_names.index(name) for name in FEET]
        q=self.robot.data.default_joint_pos[0,self.legs]
        torch.testing.assert_close(q,torch.tensor(DEFAULT_Q,device=env.device))
        self.constants=dict(
            default_q=q.clone(),limits=self.robot.data.soft_joint_pos_limits[0,self.legs].clone(),
            kp=q.new_tensor([GO2_HIP_ACTUATOR_CFG.stiffness]*2+[GO2_KNEE_ACTUATOR_CFG.stiffness]).repeat(4),
            kd=q.new_tensor([GO2_HIP_ACTUATOR_CFG.damping]*2+[GO2_KNEE_ACTUATOR_CFG.damping]).repeat(4),
            effort=q.new_tensor([GO2_HIP_ACTUATOR_CFG.effort_limit]*2+[GO2_KNEE_ACTUATOR_CFG.effort_limit]).repeat(4),
            leg_action_scale=q.new_tensor([GO2_ACTION_SCALE['.*_hip_joint'],GO2_ACTION_SCALE['.*_thigh_joint'],
                                           GO2_ACTION_SCALE['.*_calf_joint']]*4),
            terrain_posture_v2=True,terrain_rewards=True,nonwheel_collision=True,
            obstacle_progress=True,obstacle_progress_min_speed=1e-6,
            obstacle_progress_command_tolerances=(.05,.1),upright_std=.6,
            precision_optimization=env._precision_optimization_config,
            gait=env._precision_optimization_config['gait'])

    def pose(self):
        d=self.robot.data
        return torch.cat((d.root_link_pos_w[:,:2],d.heading_w[:,None]),-1)

    def state(self):
        d=self.robot.data
        z=d.root_link_pos_w[:,2]-self.field.sample(d.root_link_pos_w[:,:2])
        return torch.cat((z[:,None],d.projected_gravity_b,d.root_link_lin_vel_b,d.root_link_ang_vel_b,
                           (d.joint_pos-d.default_joint_pos)[:,self.legs],d.joint_vel[:,self.legs]),-1)

    def contacts(self):
        sensor=self.env.scene['foot_ground_contact']
        found=(sensor.data.found[:,self.contact_order]>0).float().reshape(-1,4)
        force=sensor.data.force[:,self.contact_order].reshape(-1,4,3)
        quat=self.robot.data.root_link_quat_w[:,None,:].expand(-1,4,-1)
        local=quat_apply_inverse(quat.reshape(-1,4),force.reshape(-1,3)).reshape(-1,12)
        return torch.cat((found,local),-1)

    def context(self):
        model=self.env.sim.model
        friction,com=model.geom_friction,model.body_ipos
        n=self.env.num_envs
        mu=friction[:,self.geoms,0] if friction.ndim==3 else friction[self.geoms,0].expand(n,-1)
        center=com[:,self.base] if com.ndim==3 else com[self.base].expand(n,-1)
        return torch.cat((mu,center-self.nominal_com),-1)
