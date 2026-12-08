#!/usr/bin/env python3
"""Composite ghost_capture attempts into one video: every attempt drawn translucently over one shared level.

Each attempt's frame is placed at its world scroll position, so the level's static background lines up across
attempts. Per pixel, the background is the most common colour among the attempts that cover it (Marios differ
between attempts, so they drop out of it); every attempt then contributes the pixels where it differs from that
background (its Mario, plus enemies it changed) at ALPHA. The camera follows the furthest live attempt.

Usage: ghosts.py CAPTURE_DIR OUT.mp4 [--width 427] [--scale 4] [--alpha 0.35] [--fps 60] [--label TEXT]
Needs numpy, Pillow and ffmpeg.
"""
import argparse
import gzip
import json
import subprocess
from pathlib import Path

import numpy as np

HEADER = np.dtype([('frame', '<i4'), ('left', '<i4'), ('x', '<i4'), ('y', '<i2'), ('status', 'u1'), ('alive', 'u1')])
FRAME = 256 * 240
HUD = 32   # rows of the status bar



def read_attempt(path):
    """Yield (header, 240x256 uint8 colour indices) for each frame of one attempt."""
    with gzip.open(path, 'rb') as f:
        while True:
            h = f.read(HEADER.itemsize)
            if len(h) < HEADER.itemsize:
                return
            pixels = f.read(FRAME)
            yield np.frombuffer(h, HEADER)[0], np.frombuffer(pixels, np.uint8).reshape(240, 256)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('capture', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--width', type=int, default=427)    # 16:9 at 240 rows
    p.add_argument('--scale', type=int, default=4)
    p.add_argument('--alpha', type=float, default=0.35)
    p.add_argument('--fps', type=int, default=60)
    p.add_argument('--label', default='')
    p.add_argument('--max-frames', type=int, default=0)
    a = p.parse_args()
    paths = sorted(a.capture.glob('attempt_*.bin.gz'))
    assert paths, f'no attempts in {a.capture}'
    palette = np.array(json.loads((a.capture / 'palette.json').read_text()), np.float32)   # from the emulator
    streams = [read_attempt(x) for x in paths]
    current = [next(s, None) for s in streams]
    W, H = a.width, 240
    ffmpeg = subprocess.Popen(
        ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W*a.scale}x{H*a.scale}',
         '-r', str(a.fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '16', str(a.out)],
        stdin=subprocess.PIPE)
    camera = None
    world = np.full((H, 4096), 255, np.uint8)   # what each world column last looked like (255 = never seen)
    t = 0
    while any(c is not None for c in current) and (a.max_frames <= 0 or t < a.max_frames):
        live = [(h, img) for c in current if c is not None for h, img in [c]]
        # Camera: the furthest attempt still playing (or any, once all have ended). The window's right edge is that
        # attempt's own screen edge, so everything shown has been on some attempt's screen.
        playing = [(h, img) for h, img in live if h['alive']] or live
        lead_h, lead_img = max(playing, key=lambda c: int(c[0]['x']))
        target = int(lead_h['left']) + 256 - W
        # Follow forward only, except when the lead teleports (maze loop-back, pipe): then jump with it.
        camera = max(0, target if camera is None or abs(target - camera) > 256 else max(camera, target))
        # Stack each attempt's view of the camera window; 255 marks columns that attempt's screen does not cover.
        stack = np.full((len(live), H, W), 255, np.uint8)
        for k, (h, img) in enumerate(live):
            off = int(h['left']) - camera
            lo, hi = max(0, off), min(W, off + 256)
            if lo < hi:
                stack[k, :, lo:hi] = img[:, lo - off:hi - off]
        # Most common colour per pixel: one bincount over (colour, pixel) pairs of the covered entries.
        flat = stack.reshape(len(live), -1)
        covered = flat != 255
        pixel = np.broadcast_to(np.arange(H * W), flat.shape)
        counts = np.bincount(flat[covered].astype(np.int64) * (H * W) + pixel[covered],
                             minlength=64 * H * W).reshape(64, H * W)
        background = counts.argmax(0).astype(np.uint8).reshape(H, W)
        known = covered.any(0).reshape(H, W)
        # Remember the level: columns no attempt covers now show what was last seen there.
        need = camera + W
        if world.shape[1] < need:
            world = np.concatenate([world, np.full((H, need - world.shape[1] + 1024), 255, np.uint8)], 1)
        view = world[:, camera:camera + W]
        view[known] = background[known]
        background = view.copy()
        known = background != 255
        rgb = palette[np.where(known, background, 0)]
        rgb[~known] = 0
        for k in range(len(live)):
            ghost = (stack[k] != 255) & (stack[k] != background)
            ghost[:HUD] = False
            rgb[ghost] = (1 - a.alpha) * rgb[ghost] + a.alpha * palette[stack[k][ghost]]
        # Status bar (score, time) from the lead attempt only: it differs between attempts.
        off = int(lead_h['left']) - camera
        rgb[:HUD, :] = palette[lead_img[HUD, 0]]   # outside the lead's screen: its sky colour
        lo, hi = max(0, off), min(W, off + 256)
        if lo < hi:
            rgb[:HUD, lo:hi] = palette[lead_img[:HUD, lo - off:hi - off]]
        frame = np.repeat(np.repeat(rgb.clip(0, 255).astype(np.uint8), a.scale, 0), a.scale, 1)
        ffmpeg.stdin.write(frame.tobytes())
        t += 1
        current = [next(s, None) if c is not None else None for s, c in zip(streams, current)]
    ffmpeg.stdin.close()
    ffmpeg.wait()
    summary = [json.loads(line) for line in (a.capture / 'attempts.json').read_text().splitlines()]
    clears = sum(s['status'] == 1 for s in summary)
    print(f'ghosts: {a.out} ({t} frames, {len(paths)} attempts, {clears} clears)')


if __name__ == '__main__':
    main()
