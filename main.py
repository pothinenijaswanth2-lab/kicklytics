"""Kicklytics live tracker. Needs a camera and the private C9 model file; "python demo.py" needs neither.

  python main.py --model /path/to/c9_full.npz
"""
import argparse

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True)
    p.add_argument('--camera', type=int, default=0)
    p.add_argument('--rotate', type=int, choices=(0, 90, 180, 270), default=0, help='use 90 for a camera mounted sideways')
    a = p.parse_args()
    from kicklytics.app import run
    run(a.model, a.camera, a.rotate)
