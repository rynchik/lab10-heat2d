"""Полные параметры задания, реальные пробы, графики и анимация."""

import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import numpy as np
from mpi4py import MPI
import mpi4py
from solver import solve, EPS

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report"
REPEATS = 3


def worker(mode):
    comm = MPI.COMM_WORLD
    solve(mode, 200, 200, 20, 0.02)
    reference = solve("serial")[3] if comm.rank == 0 else None
    samples, errors = [], []
    for _ in range(REPEATS):
        comm.Barrier()
        start = MPI.Wtime()
        result = solve(mode)
        elapsed = comm.reduce(MPI.Wtime() - start, op=MPI.MAX, root=0)
        if comm.rank == 0:
            np.testing.assert_allclose(result[3], reference, rtol=1e-12, atol=1e-14)
            samples.append(elapsed)
            errors.append(float(np.max(abs(result[3] - reference))))
    if comm.rank == 0:
        print(
            json.dumps(
                dict(
                    mode=mode,
                    processes=comm.size,
                    samples_s=samples,
                    mean_s=float(np.mean(samples)),
                    std_s=float(np.std(samples, ddof=1)),
                    max_error=max(errors),
                )
            )
        )


def plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    data = np.load(REPORT / "solution.npz")
    lo, hi = float(data["u"].min()), float(data["u"].max())
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, k in zip(axes, [0, 2, 4]):
        im = ax.imshow(
            data["u"][k].T,
            origin="lower",
            extent=[-2, 2, -2, 2],
            vmin=lo,
            vmax=hi,
            cmap="coolwarm",
        )
        ax.set(
            xlabel="Координата x", ylabel="Координата y", title=f"t={data['t'][k]:g}"
        )
    fig.colorbar(im, ax=axes, label="Температура u", shrink=0.8)
    fig.suptitle("Двумерная нелинейная теплопроводность")
    fig.savefig(REPORT / "solution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for mode, label in [("stripes", "Полосы по x"), ("grid", "Двумерные блоки")]:
        chosen = [r for r in rows if r["mode"] == mode]
        for ax, metric in zip(axes, ["mean_s", "speedup", "efficiency"]):
            ax.plot(
                [r["processes"] for r in chosen],
                [r[metric] for r in chosen],
                "o-",
                label=label,
            )
    axes[0].axhline(
        rows[0]["mean_s"], color="gray", linestyle="--", label="Последовательно"
    )
    for ax, label in zip(axes, ["Время, с", "Ускорение Tseq/Tp", "Эффективность S/p"]):
        ax.set(xlabel="Число MPI-процессов", ylabel=label, xticks=[2, 4, 8, 16])
        ax.grid(alpha=0.3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.suptitle("Nx=Ny=200, M=4000, T=4; среднее трёх запусков")
    fig.tight_layout(rect=[0, 0.12, 1, 0.95])
    fig.savefig(REPORT / "performance.png", dpi=150)
    plt.close(fig)


def animation(result):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    x, y, t, u = result
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(
        u[0].T,
        origin="lower",
        extent=[-2, 2, -2, 2],
        vmin=float(u.min()),
        vmax=float(u.max()),
        cmap="coolwarm",
    )
    ax.set(xlabel="Координата x", ylabel="Координата y")
    title = ax.set_title("")
    fig.colorbar(im, ax=ax, label="Температура u")
    fig.tight_layout()

    def update(k):
        im.set_data(u[k].T)
        title.set_text(f"Двумерная теплопроводность, t={t[k]:.1f}")
        return im, title

    movie = FuncAnimation(fig, update, frames=len(t), interval=200)
    movie.save(REPORT / "animation.gif", writer=PillowWriter(fps=5), dpi=90)
    plt.close(fig)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
        return
    REPORT.mkdir(exist_ok=True)
    path = REPORT / "raw.json"
    data = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else dict(
            nx=200,
            ny=200,
            steps=4000,
            end=4.0,
            eps=EPS,
            repeats=REPEATS,
            warmup_steps=20,
            python=platform.python_version(),
            numpy=np.__version__,
            mpi4py=mpi4py.__version__,
            mpi=MPI.Get_library_version().strip(),
            platform=platform.platform(),
            logical_cpus=os.cpu_count(),
            thread_limits=1,
            mpi_pin=False,
            rows=[],
        )
    )

    def save():
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    if not data["rows"]:
        solve("serial", 200, 200, 20, 0.02)
        samples = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            result = solve("serial")
            samples.append(time.perf_counter() - start)
        x, y, t, u = result
        np.savez_compressed(REPORT / "solution.npz", x=x, y=y, t=t[::5], u=u[::5])
        animation(result)
        data["rows"].append(
            dict(
                mode="serial",
                processes=1,
                samples_s=samples,
                mean_s=float(np.mean(samples)),
                std_s=float(np.std(samples, ddof=1)),
                max_error=0.0,
            )
        )
        save()
    env = os.environ.copy()
    for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        env[key] = "1"
    env.update(I_MPI_PIN="0", OMPI_MCA_rmaps_base_oversubscribe="1")
    for mode in ["stripes", "grid"]:
        for p in [2, 4, 8, 16]:
            if any(r["mode"] == mode and r["processes"] == p for r in data["rows"]):
                continue
            print(f"{mode}, p={p}", flush=True)
            result = subprocess.run(
                [
                    os.environ.get("MPIEXEC", "mpiexec"),
                    "-n",
                    str(p),
                    sys.executable,
                    str(ROOT / "benchmark.py"),
                    "--worker",
                    mode,
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=3600,
            )
            data["rows"].append(json.loads(result.stdout.strip().splitlines()[-1]))
            save()
    for r in data["rows"]:
        r["speedup"] = data["rows"][0]["mean_s"] / r["mean_s"]
        r["efficiency"] = r["speedup"] / r["processes"]
    with (REPORT / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = [
            "mode",
            "processes",
            "mean_s",
            "std_s",
            "speedup",
            "efficiency",
            "max_error",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data["rows"])
    plot(data["rows"])


if __name__ == "__main__":
    main()
