"""Запуск одной из трёх версий двумерной явной схемы."""

import argparse
import numpy as np
from mpi4py import MPI
from solver import solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["serial", "stripes", "grid"])
    parser.add_argument("--nx", type=int, default=200)
    parser.add_argument("--ny", type=int, default=200)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--end", type=float, default=4.0)
    parser.add_argument("--output", default="solution.npz")
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    if args.mode == "serial" and comm.size != 1:
        parser.error("serial запускается одним процессом")
    comm.Barrier()
    start = MPI.Wtime()
    try:
        result = solve(args.mode, args.nx, args.ny, args.steps, args.end)
    except ValueError as exc:
        if comm.rank == 0:
            print(f"Ошибка: {exc}")
        raise SystemExit(1)
    elapsed = comm.reduce(MPI.Wtime() - start, op=MPI.MAX, root=0)
    if comm.rank == 0:
        x, y, t, u = result
        np.savez_compressed(args.output, x=x, y=y, t=t, u=u)
        print(
            f"{args.mode}: p={comm.size}, time={elapsed:.6f}s, range=[{u[-1].min():.6f},{u[-1].max():.6f}]"
        )


if __name__ == "__main__":
    main()
