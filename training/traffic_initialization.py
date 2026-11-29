"""Warm starts for a legacy ACPPO base or a matching, already trained traffic policy."""
import hashlib
from pathlib import Path
import torch


def inherit_traffic(model, path, modules):
    from transfer_models import TRAFFIC_POLICY_VERSION, TRAFFIC_OBS_DIM
    path = Path(path)
    old = torch.load(path, map_location='cpu', weights_only=True)
    if (old.get('algo'), old.get('policy_version'), old.get('obs_dim'), old.get('modules')) != (
            'acppo', TRAFFIC_POLICY_VERSION, TRAFFIC_OBS_DIM, modules):
        raise ValueError('traffic warm start requires a matching trained module mask and policy version')
    if old.get('steps', 0) <= 0 or not all(torch.isfinite(t).all() for t in old['model'].values()):
        raise ValueError('invalid trained traffic checkpoint')
    model.load_state_dict(old['model'], strict=True)
    return {'parent_training_steps': old.get('parent_training_steps', 0) + old['steps'],
            'parent_stage_steps': old['steps'], 'parent_training_seed': old.get('seed'),
            'parent_checkpoint_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'ancestor_checkpoint_sha256': old.get('parent_checkpoint_sha256'),
            'initialization': 'traffic ACPPO full policy; fresh optimizer; steps count additional interaction'}


def inherit_base(model, path):
    path=Path(path)
    old=torch.load(path,map_location='cpu',weights_only=True)
    if old.get('algo')!='acppo' or old.get('obs_dim')!=60 or old.get('policy_version') is not None or not isinstance(old.get('steps'),int) or old['steps']<1:
        raise ValueError('--init-from-acppo needs a trained local legacy 60-feature ACPPO policy')
    new=model.state_dict()
    additions=('ray_encoder.','alt_projection.','view_projection.','actor_intent.','critic_intent.')
    common={k for k in new if not k.startswith(additions)}
    if not common or len(common)==len(new) or set(old['model'])!=common:
        raise ValueError('pretrained base layer names do not match this traffic policy')
    for k in common:
        value=old['model'][k]
        if value.shape!=new[k].shape or not torch.isfinite(value).all():
            raise ValueError(f'incompatible base weight: {k}')
        new[k]=value
    model.load_state_dict(new,strict=True)
    return {'parent_training_steps':old['steps'],'parent_training_seed':old.get('seed'),
            'parent_checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'initialization':'legacy-acppo-transfer; fresh optimizer; steps count additional interaction'}
