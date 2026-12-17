"""Render raw RGB and exact observation RGB on one simulation-time clock."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw


def package(case):
    case = Path(case)
    result = json.loads((case / 'result.json').read_text())
    summary = json.loads((case / 'run/summary.json').read_text())
    world = summary['worlds'][0]
    physics = summary['resolved_physics']
    dt = physics['physics_dt'] * physics['control_decimation']
    stride = summary['config']['video_every_n_actions']
    observations = [json.loads(line) for line in (case / 'observations.jsonl').read_text().splitlines()]
    origin = observations[0]['time_s']
    times = np.array([row['time_s'] - origin for row in observations])
    duration = world['steps'] * dt
    fps, frames = 10, math.ceil(duration * 10) + 1
    alpha = result['alpha_sim_weight']
    schedule = result.get('receipt', {}).get('alpha_schedule')
    path = case / 'before_after.mp4'
    raw_path = case / 'run' / f"world_{world['world_index']:03d}.mp4"
    cached_index, cached_images = None, None
    with av.open(str(raw_path)) as source, av.open(str(path), 'w', options={'movflags': '+faststart'}) as output:
        stream = output.add_stream('libx264', rate=fps)
        stream.width, stream.height, stream.pix_fmt = 960, 872, 'yuv420p'
        stream.codec_context.thread_count = 2
        stream.options = {'crf': '23', 'preset': 'fast'}
        reader = iter(source.decode(video=0))
        raw = next(reader).to_image()
        raw_index = 0
        poster = None
        for number in range(frames):
            t = min(number / fps, duration)
            wanted_raw = int(math.floor(t / (dt * stride) + 1e-8))
            while raw_index < wanted_raw:
                try:
                    raw = next(reader).to_image()
                except StopIteration:
                    break
                raw_index += 1
            observed = max(0, int(np.searchsorted(times, t + 1e-8, side='right')) - 1)
            if observed != cached_index:
                folder = case / 'policy_observations' / f'{observed:04d}'
                cached_images = {label: [Image.open(folder / f'{cam}_{label}.png').convert('RGB')
                                        for cam in ('top', 'left', 'right')]
                                 for label in ('converted', 'policy')}
                cached_index = observed
            canvas = Image.new('RGB', (960, 872), '#151a23')
            draw = ImageDraw.Draw(canvas)
            status = 'SUCCESS' if result['success'] else 'FAILED'
            if schedule:
                active_alpha = observations[observed]['alpha_sim_weight']
                title = (f'World {world["world_index"]} | policy seed={summary["config"]["policy_seed"]} '
                         f'| sim RGB={active_alpha*100:g}% | inference={observed+1} '
                         f'| switch after N={schedule["initial_inferences"]} | {status} | sim t={t:.1f}s')
            else:
                title = (f'World {world["world_index"]} | policy seed={summary["config"]["policy_seed"]} '
                         f'| original sim weight alpha={alpha:g} | {status} | sim t={t:.1f}s')
            draw.text((12, 10), title, fill='white')
            rows = [('Original simulation render', None),
                    ('RobotDLSS RGB (observation cadence)' if alpha < 1 else 'RobotDLSS disabled: original RGB', 'converted'),
                    ('RGB supplied to policy (observation cadence)', 'policy')]
            for row, (label, key) in enumerate(rows):
                y = 36 + row * 276
                draw.text((12, y), label, fill='#eeeeee')
                for col, cam in enumerate(('top', 'left', 'right')):
                    x = col * 320
                    draw.text((x + 8, y + 18), cam, fill='#b8c9df')
                    if key is None:
                        view = raw.crop((col * raw.width // 3, 0, (col + 1) * raw.width // 3, raw.height))
                    else:
                        view = cached_images[key][col]
                    canvas.paste(view.resize((320, 240)), (x, y + 36))
            if poster is None:
                poster = canvas.copy()
            for packet in stream.encode(av.VideoFrame.from_image(canvas)):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    poster.save(case / 'poster.jpg', quality=92)
    with av.open(str(path)) as video:
        decoded = sum(1 for _ in video.decode(video=0))
    if decoded != frames:
        raise RuntimeError(f'Video frame count {decoded} != {frames}')
    report = dict(world_index=world['world_index'], policy_seed=summary['config']['policy_seed'],
                  alpha_sim_weight=alpha, success=result['success'], reward=result['reward'],
                  max_reward=result['max_reward'], steps=result['steps'], grasp=result['grasp'],
                  duration_sim_s=duration, frames=frames, fps=fps,
                  policy_observations=len(observations), observation_cadence='held until next actual observation',
                  raw_cadence='native raw video sampled every three control actions',
                  bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if schedule:
        report['alpha_schedule'] = schedule
    (case / 'video_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('case', type=Path)
    package(parser.parse_args().case)
