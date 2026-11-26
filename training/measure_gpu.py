"""Run a Python training command under the current interpreter and sample whole-GPU VRAM."""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path


def sample(index):
    result = subprocess.check_output([
        'nvidia-smi', '-i', str(index), '--query-gpu=memory.used,memory.total',
        '--format=csv,noheader,nounits',
    ], text=True)
    return tuple(map(int, result.strip().split(',')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('command', nargs=argparse.REMAINDER, help='Python script and arguments after --')
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('provide a training script after --')
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open('x', newline='', encoding='utf-8') as f:
        rows = csv.writer(f)
        rows.writerow(['elapsed_seconds', 'phase', 'gpu_used_mib', 'gpu_total_mib'])
        before, total = sample(args.gpu)
        rows.writerow([0, 'before', before, total]); f.flush()
        start = time.monotonic()
        proc = subprocess.Popen([sys.executable, '-u', *command])
        peak = before
        try:
            while proc.poll() is None:
                used, total = sample(args.gpu)
                rows.writerow([round(time.monotonic() - start, 3), 'running', used, total]); f.flush()
                peak = max(peak, used)
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                proc.terminate(); proc.wait()
        print(f'Whole GPU: before={before} MiB; sampled peak={peak} MiB; total={total} MiB; delta={peak-before:+} MiB', flush=True)
        return proc.returncode


if __name__ == '__main__':
    sys.exit(main())
