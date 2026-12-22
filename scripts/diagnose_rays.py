#!/usr/bin/env python3
"""Find out what the acoustic engine's ray efficiency means, and whether RT60 is affected.

check_soundspaces_install.py reports the fraction of indirect rays that hit
geometry. This script separates the possible reasons for a value below 1:
sound transmission through walls, loss accumulated over many reflections, or
real holes. It prints, with transmission on and off and for several ray depths:

  1. the library's default settings;
  2. a perfectly closed 8 x 5 x 3 m box, next to the Sabine and Eyring RT60;
  3. the response of ambisonic channels 1-3 to a source on each world axis;
  4. one sealed room.

Run it where check_soundspaces_install.py runs:
  python diagnose_rays.py --scene ur6pFq6Qu1A_sealed_r11 --region 11
"""
import argparse
import ctypes as C
import json
from pathlib import Path

from check_soundspaces_install import (DEFAULT_THREADS, SCREENING_DIRS, WORKSPACE_ROOT, find_room,
                                       make_sim)
import numpy as np

from rir_metrics import metrics

BOX = (8.0, 3.0, 5.0)          # x, y (up), z in metres
SAMPLE_RATE = 48000
SIZE_FIELDS = ('thisSize', 'frequencyBands', 'directSHOrder', 'indirectSHOrder', 'directRayCount',
               'indirectRayCount', 'indirectRayDepth', 'sourceRayCount', 'sourceRayDepth',
               'maxDiffractionOrder', 'threadCount')
FLOAT_FIELDS = ('sampleRate', 'maxIRLength', 'unitScale', 'globalVolume')
BOOL_FIELDS = ('direct', 'indirect', 'diffraction', 'transmission', 'meshSimplification',
               'temporalCoherence')


class Config(C.Structure):
    """RLRA_ContextConfiguration."""
    _pack_ = 1
    _fields_ = ([(n, C.c_size_t) for n in SIZE_FIELDS] + [(n, C.c_float) for n in FLOAT_FIELDS]
                + [(n, C.c_float * 3) for n in ('hrtfRight', 'hrtfUp', 'hrtfBack')]
                + [(n, C.c_uint8) for n in BOOL_FIELDS])


class Layout(C.Structure):
    """RLRA_ChannelLayout."""
    _pack_ = 1
    _fields_ = [('channelCount', C.c_size_t), ('type', C.c_int)]


def load_library():
    """The same library file that habitat_sim has already loaded."""
    for line in Path('/proc/self/maps').read_text().splitlines():
        if 'libRLRAudioPropagation' in line:
            lib = C.CDLL(line.split(maxsplit=5)[-1])
            break
    else:
        raise SystemExit('libRLRAudioPropagation is not loaded by habitat_sim')
    lib.RLRA_GetIRChannel.restype = C.POINTER(C.c_float)
    lib.RLRA_GetIRSampleCount.restype = C.c_size_t
    lib.RLRA_GetIndirectRayEfficiency.restype = C.c_float
    return lib


def ok(error):
    if error:
        raise SystemExit(f'RLRAudioPropagation error {error}')


def default_config(lib):
    cfg = Config(thisSize=C.sizeof(Config))
    ok(lib.RLRA_ContextConfigurationDefault(C.byref(cfg)))
    return cfg


def box_ir(lib, args, material, receiver, source, channels=4, **settings):
    """Ambisonic IR (channels, samples) and ray efficiency in the closed box."""
    cfg = default_config(lib)
    cfg.sampleRate, cfg.threadCount, cfg.indirectRayCount = SAMPLE_RATE, args.threads, args.rays
    for k, v in settings.items():
        setattr(cfg, k, v)
    ctx, i0 = C.c_void_p(), C.c_size_t(0)
    vec = C.c_float * 3
    ok(lib.RLRA_CreateContext(C.byref(ctx), C.byref(cfg)))
    try:
        ok(lib.RLRA_SetMaterialDatabaseJSON(ctx, str(args.materials).encode()))
        ok(lib.RLRA_AddObject(ctx))
        faces = (C.c_char_p * 6)(*[material.encode()] * 6)
        ok(lib.RLRA_SetObjectBox(ctx, i0, vec(0, 0, 0), vec(*BOX), faces))
        ok(lib.RLRA_AddListener(ctx, C.byref(Layout(channelCount=channels, type=7))))
        ok(lib.RLRA_AddSource(ctx))
        ok(lib.RLRA_SetListenerPosition(ctx, i0, vec(*receiver)))
        ok(lib.RLRA_SetSourcePosition(ctx, i0, vec(*source)))
        ok(lib.RLRA_Simulate(ctx))
        n = lib.RLRA_GetIRSampleCount(ctx, i0, i0)
        ir = np.stack([np.ctypeslib.as_array(lib.RLRA_GetIRChannel(ctx, i0, i0, C.c_size_t(c)), (n,)).copy()
                       for c in range(channels)])
        return ir, float(lib.RLRA_GetIndirectRayEfficiency(ctx))
    finally:
        lib.RLRA_DestroyContext(ctx)


def rt60_text(ir):
    rows = {r['band_hz']: r for r in metrics(ir[0].astype(float), SAMPLE_RATE)}
    return '  '.join(f'{b}Hz {rows[b]["t30_s"]:.2f}s' if rows[b]['t30_s'] else f'{b}Hz n/a'
                     for b in (250, 500, 1000, 2000))


def absorption(materials, label, fc):
    for m in json.loads(materials.read_text())['materials']:
        if label in m['labels']:
            a = m['absorption']
            return float(np.interp(np.log(fc), np.log(a[0::2]), a[1::2]))
    raise SystemExit(f'No material with label {label}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scene', required=True)
    ap.add_argument('--region', type=int, required=True)
    ap.add_argument('--root', type=Path, default=WORKSPACE_ROOT / 'datasets/mp3d-habitat/mp3d')
    ap.add_argument('--screening', type=Path, nargs='+', default=SCREENING_DIRS)
    ap.add_argument('--materials', type=Path,
                    default=WORKSPACE_ROOT / 'datasets/mp3d-habitat/mp3d_material_config.json')
    ap.add_argument('--rays', type=int, default=20000)
    ap.add_argument('--threads', type=int, default=DEFAULT_THREADS)
    args = ap.parse_args()
    args.order, args.sample_rate = 1, SAMPLE_RATE
    cases = [(None, None), (False, None), (False, 1000)]
    names = {None: 'default', True: 'on', False: 'off'}

    lib = load_library()
    cfg = default_config(lib)
    print('== Library defaults ==')
    print(', '.join(f'{n}={getattr(cfg, n):g}' for n in SIZE_FIELDS[1:] + FLOAT_FIELDS + BOOL_FIELDS))

    print('\n== Closed box ==')
    x, y, z = BOX
    volume, surface = x * y * z, 2 * (x * y + y * z + x * z)
    for material in ('default', 'wall'):
        alpha = {f: absorption(args.materials, material, f) for f in (250, 500, 1000, 2000)}
        for name, area in (('Sabine', lambda a: surface * a), ('Eyring', lambda a: -surface * np.log(1 - a))):
            print(f'{material:8s} {name} RT60: '
                  + '  '.join(f'{f}Hz {0.161 * volume / area(a):.2f}s' for f, a in alpha.items()))
        for transmission, depth in cases:
            opts = {k: v for k, v in (('transmission', transmission), ('indirectRayDepth', depth))
                    if v is not None}
            ir, eff = box_ir(lib, args, material, (2.1, 1.5, 1.7), (5.3, 1.4, 3.6), **opts)
            print(f'{material:8s} transmission {names[transmission]:7s} depth {depth or "default":<7} '
                  f'efficiency {100 * eff:6.2f}%  T30 {rt60_text(ir)}', flush=True)

    print('\n== Ambisonic channels 1-3, relative to channel 0, for a source 1 m away ==')
    r = np.array([4.0, 1.5, 2.5])
    for axis, d in (('+x', (1, 0, 0)), ('+y (up)', (0, 1, 0)), ('+z', (0, 0, 1))):
        ir, _ = box_ir(lib, args, 'default', r, r + np.array(d), indirect=0)
        k = int(np.argmax(np.abs(ir[0])))
        print(f'{axis:8s} ' + '  '.join(f'ch{c} {ir[c, k] / ir[0, k]:+.2f}' for c in (1, 2, 3)))

    print(f'\n== {args.scene} region {args.region}, farthest source ==')
    settings, rec, _ = find_room(args.screening, args.scene, args.region)
    args.ear_height = settings['ear_height']
    line = rec['line']
    for transmission, depth in cases:
        sim, sensor = make_sim(args.root, args.scene, args, transmission, depth)
        try:
            state = sim.get_agent(0).get_state()
            state.position = np.array(line['receiver']['habitat_floor_xyz'])
            state.rotation = np.quaternion(1, 0, 0, 0)
            state.sensor_states = {}
            sim.get_agent(0).set_state(state, True)
            sensor.setAudioSourceTransform(np.array(line['sources'][-1]['habitat_xyz']))
            ir = np.array(sim.get_sensor_observations()['audio_sensor'])
            print(f'transmission {names[transmission]:7s} depth {depth or "default":<7} efficiency '
                  f'{100 * float(sensor.getRayEfficiency()):6.2f}%  T30 {rt60_text(ir)}', flush=True)
        finally:
            sim.close()
    print('DONE')


if __name__ == '__main__':
    main()
