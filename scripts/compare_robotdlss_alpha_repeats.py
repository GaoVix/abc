"""Compare saved policy RGB and every actual simulator control with a prior run."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def array_comparison(old, new):
    old, new = np.asarray(old), np.asarray(new)
    assert old.ndim == new.ndim and old.shape[1:] == new.shape[1:]
    count = min(len(old), len(new))
    equal = np.all(old[:count] == new[:count], axis=tuple(range(1, old.ndim)))
    differences = np.flatnonzero(~equal)
    delta = np.abs(old[:count].astype(np.float64) - new[:count].astype(np.float64))
    return dict(old_rows=len(old), new_rows=len(new), common_rows=count,
        identical=bool(len(old) == len(new) and equal.all()), matching_rows=int(equal.sum()),
        first_differing_row=int(differences[0]) if len(differences) else None,
        max_abs_difference=float(delta.max()) if delta.size else 0.0)


def encoded_controls(actions, layout):
    """Use the native scalar scaling semantics, including float32 grippers."""
    controls = np.zeros((len(actions), layout['nu']), dtype=np.float64)
    grippers = set(layout['gripper_indices'])
    for row, action in enumerate(np.asarray(actions, dtype=np.float32)):
        for index, target in enumerate(layout['control_indices']):
            value = action[index]
            if index in grippers:
                value = value * layout['gripper_scale']
            controls[row, target] = value
    return controls


def compare(prior, repeat):
    prior, repeat = Path(prior), Path(repeat)
    old_result, new_result = [json.loads((p/'result.json').read_text()) for p in (prior,repeat)]
    configs = [json.loads((p/'effective_config.json').read_text()) for p in (prior,repeat)]
    for config in configs:
        config.pop('output_dir', None)
    assert configs[0] == configs[1], 'Inference settings differ'
    old_receipt, receipt = old_result['receipt'], new_result['receipt']
    assert old_result['alpha_sim_weight'] == new_result['alpha_sim_weight']
    for key in ('initial_hashes', 'physics', 'checkpoint', 'world_seed', 'policy_seed'):
        assert old_receipt[key] == receipt[key], key
    assert receipt['policy_runtime']['strict'] and not receipt['policy_runtime']['matmul_tf32']
    assert not receipt['policy_runtime']['cudnn_tf32'] and not receipt['policy_runtime']['flash_sdp']
    assert not receipt['policy_runtime']['mem_efficient_sdp'] and receipt['policy_runtime']['math_sdp']
    observations = [[json.loads(l) for l in (p/'observations.jsonl').read_text().splitlines()]
                    for p in (prior,repeat)]
    rgb = {cam: {kind: dict(common_frames=0, matching_frames=0, first_differing_frame=None,
               max_abs_pixel_difference=0) for kind in ('sim','converted','policy')}
           for cam in ('top','left','right')}
    pixel_checks = 0
    for frame, (old,new) in enumerate(zip(*observations)):
        for cam in rgb:
            for kind in rgb[cam]:
                arrays = []
                for path, record in ((prior,old),(repeat,new)):
                    array = np.array(Image.open(path/'policy_observations'/f'{frame:04d}'/f'{cam}_{kind}.png'))
                    digest = hashlib.sha256(array.transpose(2,0,1).tobytes()).hexdigest()
                    assert digest == record['hashes'][cam][kind], 'Saved pixels differ from actual observation hash'
                    arrays.append(array)
                stats = rgb[cam][kind]
                stats['common_frames'] += 1
                equal = old['hashes'][cam][kind] == new['hashes'][cam][kind]
                stats['matching_frames'] += int(equal)
                if not equal:
                    if stats['first_differing_frame'] is None:
                        stats['first_differing_frame'] = frame
                    delta = np.abs(arrays[0].astype(np.int16)-arrays[1].astype(np.int16))
                    stats['max_abs_pixel_difference'] = max(stats['max_abs_pixel_difference'],int(delta.max()))
                pixel_checks += 2
    for cam in rgb.values():
        for stats in cam.values():
            stats['identical'] = (len(observations[0]) == len(observations[1]) == stats['matching_frames'])
    old_trace, new_trace = [np.load(p/'trajectory.npz') for p in (prior,repeat)]
    layout = receipt['trajectory_layout']
    nq,nv,nu = (layout[k] for k in ('nq','nv','nu'))
    assert old_trace['state'].shape[1] == new_trace['state'].shape[1] == nq+nv+nu
    old_ctrl,new_ctrl = [t['state'][1:,nq+nv:] for t in (old_trace,new_trace)]
    actions = np.load(repeat/'executed_actions.npz')['action']
    assert np.array_equal(encoded_controls(actions,layout),new_ctrl), 'Raw actions do not match recorded simulator targets'
    controls = array_comparison(old_ctrl,new_ctrl)
    old_scaled = old_ctrl[:,layout['control_indices']].astype(np.float64)
    old_scaled[:,layout['gripper_indices']] /= layout['gripper_scale']
    raw_vs_reconstructed = array_comparison(old_scaled.astype(np.float32),actions)
    memory = [json.loads(l) for l in (repeat/'run/robotdlss/episode_000_seed20260580/memory.jsonl').read_text().splitlines()]
    assert len(memory) == len(observations[1]) and memory[0]['previous_time_s'] is None
    assert all(m['temporal'] and m['memory'] and m['anchor_time_s'] == 0 for m in memory)
    assert all(b['previous_time_s'] == a['time_s'] for a,b in zip(memory,memory[1:]))
    assert all(all(m['generator_context'][c]['memory_supplied'] for c in rgb) for m in memory[1:])
    physics_state = array_comparison(old_trace['state'],new_trace['state'])
    timestamps = array_comparison(np.array([o['time_s'] for o in observations[0]])[:,None],
                                 np.array([o['time_s'] for o in observations[1]])[:,None])
    report = dict(alpha=old_result['alpha_sim_weight'],prior=str(prior),repeat=str(repeat),
        config_matches=True,initial_physics_matches=True,policy_runtime=receipt['policy_runtime'],
        old_success=old_result['success'],new_success=new_result['success'],
        old_steps=old_result['steps'],new_steps=new_result['steps'],
        old_observations=len(observations[0]),new_observations=len(observations[1]),
        rgb=rgb,saved_png_hashes_verified=pixel_checks,observation_timestamps=timestamps,
        executed_simulator_controls=controls,physics_state=physics_state,
        repeat_raw_policy_actions_recorded=True,repeat_actions_encode_to_recorded_ctrl=True,
        raw_actions_vs_reconstructed_prior=raw_vs_reconstructed,
        action_comparison_note='Prior raw policy actions were not saved. Exact comparison uses actual simulator ctrl targets; reconstructed gripper policy values can differ by float32 scaling roundoff.',
        continuous_memory=True,full_recorded_reproduction=bool(physics_state['identical'] and timestamps['identical']
            and controls['identical'] and all(s['identical'] for c in rgb.values() for s in c.values())))
    (repeat/'repeatability.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
