"""Check the actual node's real/sim files before allocating GPU model weights."""

import argparse
import json
from pathlib import Path


def verify_sources(cache_root, real_cache_root, sim_cache_root=None):
    import numpy as np
    from abc_minimal.camera_parameters import load_camera_parameters, load_camera_average
    from abc_minimal.config import DiTConfig
    from abc_minimal.dataloader import scan_episodes

    cache, real = Path(cache_root).expanduser(), Path(real_cache_root).expanduser()
    sim = Path(sim_cache_root).expanduser() if sim_cache_root is not None else cache
    receipt = json.loads((cache / 'calibrated_sim_setup.json').read_text())
    if receipt.get('stage') != 'validated':
        raise ValueError('Prepared data receipt is not validated')
    average = load_camera_average(cache / 'camera_average.json', reference_frame='top')
    result = dict(real_cache_root=str(real), sim_cache_root=str(sim),
                  shared_camera_average=str(cache / 'camera_average.json'), splits={})
    for split in ('train_real', 'val_real', 'train_sim', 'val_sim'):
        path = (real if split.endswith('_real') else sim) / split
        if not path.is_dir():
            raise ValueError('Training split is not a directory: ' + str(path))
    for split in ('train_real', 'val_real', 'train_sim', 'val_sim'):
        root = (real if split.endswith('_real') else sim) / split
        episodes = scan_episodes(root, 'validation', DiTConfig())
        actual = dict(episodes=len(episodes), frames=sum(x[1] for x in episodes),
                      usable_chunks=sum(x[2] for x in episodes))
        expected = {key: receipt['splits'][split][key] for key in actual}
        if actual != expected:
            raise ValueError(f'{split}: expected {expected}, actual {actual}; source={root}')
        seen_trajectories = set()
        for episode, length, *_ in episodes:
            for filename in ('states_actions.bin', 'combined_camera-images-rgb.mp4',
                             'camera_parameters.json', 'camera_parameters.npy', 'camera_directions.npy'):
                path = episode / filename
                if not path.is_file() or path.stat().st_size == 0:
                    raise ValueError('Missing/zero-byte training file: ' + str(path))
            if (episode / 'states_actions.bin').stat().st_size != length * 224:
                raise ValueError('Invalid state/action file length: ' + str(episode))
            description, frames = load_camera_parameters(str(episode.resolve()))
            if (description['reference_frame'] != 'top' or description.get('pose_source') != 'original_rgb_state'
                    or len(frames) != length):
                raise ValueError('Camera/state format or frame mismatch: ' + str(episode))
            directions = np.load(episode / 'camera_directions.npy', mmap_mode='r', allow_pickle=False)
            if directions.shape != (len(description['camera_keys']), 3, *description['ray_image_size']):
                raise ValueError('Invalid camera direction table: ' + str(episode))
            metadata = json.loads((episode / 'episode_metadata.json').read_text())
            state = Path(metadata['sequence_ik']['state_result']).expanduser()
            if not state.is_absolute():
                state = episode / state
            state = state.resolve()
            if not state.is_file() or state.stat().st_size == 0:
                raise ValueError('Full IK state provenance missing/empty: ' + str(state))
            seen_trajectories.add(str(state))
        actual['full_source_sequences'] = len(seen_trajectories)
        result['splits'][split] = dict(source=str(root), **actual)
        print('PASS: actual node data ' + split + ': ' + json.dumps(result['splits'][split]), flush=True)
    assert average.shape == (4, 4)
    print('PASS: both domains use the prepared NEW shared camera mean: ' + result['shared_camera_average'], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-root', type=Path, required=True)
    parser.add_argument('--real-cache-root', type=Path, required=True)
    parser.add_argument('--sim-cache-root', type=Path)
    args = parser.parse_args()
    verify_sources(args.cache_root, args.real_cache_root, args.sim_cache_root)


if __name__ == '__main__':
    main()
