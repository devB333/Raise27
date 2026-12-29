"""Stage 0: check that this machine's GPU can run the pipeline. Needs no downloads.

Run it once after installing on a new machine. It exits with status 1 and says what to do
if PyTorch cannot use the GPU; without it the pipeline would fall back to CPU.
"""

import sys

import _bootstrap  # noqa: F401

from halluprobe.envcheck import describe_system, run_checks


def main():
    print(describe_system())
    checks = run_checks()
    for check in checks:
        print(f"[{'ok' if check.ok else 'FAIL'}] {check.name}: {check.detail}")
        if check.fix:
            print(f"       {check.fix}")
    if all(check.ok for check in checks):
        print("\nThe GPU is ready. With device: auto in config.yaml every stage will use it.")
        return 0
    print("\nThe GPU is not usable yet. The pipeline would still run, but on CPU.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
