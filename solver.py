"""Явная пятиточечная схема: последовательно, полосы и двумерные блоки."""

import numpy as np
from mpi4py import MPI

EPS = 10 ** (-1.5)


def partition(n, p):
    counts = np.full(p, n // p, dtype=int)
    counts[: n % p] += 1
    offsets = np.r_[0, np.cumsum(counts[:-1])]
    return counts, offsets


def initial(x, y):
    return 0.5 * np.tanh(((x - 0.5) ** 2 + (y - 0.5) ** 2 - 0.35**2) / EPS) - 0.17


def advance(u, v, hx, hy, dt):
    z = u[1:-1, 1:-1]
    xp, xm, yp, ym = u[2:, 1:-1], u[:-2, 1:-1], u[1:-1, 2:], u[1:-1, :-2]
    v[1:-1, 1:-1] = z + dt * (
        EPS * ((xp - 2 * z + xm) / hx**2 + (yp - 2 * z + ym) / hy**2)
        + z * ((xp - xm) / (2 * hx) + (yp - ym) / (2 * hy))
        + z**3
    )


def solve(mode="serial", nx=200, ny=200, steps=4000, end=4.0, comm=MPI.COMM_WORLD):
    if mode not in ["serial", "stripes", "grid"]:
        raise ValueError("Неизвестная версия")
    p = 1 if mode == "serial" else comm.size
    if nx < 2 or ny < 2 or steps < 1 or not np.isfinite(end) or end <= 0:
        raise ValueError("Нужны Nx,Ny>=2, M>=1, конечное T>0")
    hx, hy, dt = 4 / nx, 4 / ny, end / steps
    if EPS * dt * (1 / hx**2 + 1 / hy**2) > 0.5:
        raise ValueError("Нарушено диффузионное условие устойчивости")
    dims = (p, 1) if mode != "grid" else tuple(MPI.Compute_dims(p, 2))
    if dims[0] > nx - 1 or dims[1] > ny - 1:
        raise ValueError(
            "Недостаточно внутренних узлов: пустые блоки не поддерживаются"
        )
    cart = None
    if mode != "serial":
        cart = comm.Create_cart(
            [p] if mode == "stripes" else dims,
            periods=[False] if mode == "stripes" else [False, False],
            reorder=True,
        )
    try:
        root, coord = 0, (0, 0)
        if cart is not None:
            old, new = comm.Get_group(), cart.Get_group()
            root = old.Translate_ranks([0], new)[0]
            old.Free()
            new.Free()
            coords = cart.Get_coords(cart.rank)
            coord = (coords[0], 0) if mode == "stripes" else tuple(coords)
        cx, ox = partition(nx - 1, dims[0])
        cy, oy = partition(ny - 1, dims[1])
        i, j = coord
        sx, sy = int(cx[i]), int(cy[j])
        ix, iy = int(ox[i]) + 1, int(oy[j]) + 1
        x, y = np.linspace(-2, 2, nx + 1), np.linspace(-2, 2, ny + 1)
        u = np.full((sx + 2, sy + 2), 0.33)
        u[1:-1, 1:-1] = initial(x[ix : ix + sx, None], y[None, iy : iy + sy])
        v = np.full_like(u, 0.33)
        if cart is not None:
            left, right = cart.Shift(0, 1)
            bottom, top = (
                cart.Shift(1, 1) if mode == "grid" else (MPI.PROC_NULL, MPI.PROC_NULL)
            )
            recv_x = np.empty(sy)
            recv_y = np.empty(sx)
        checkpoints = sorted(set(np.linspace(0, steps, min(21, steps + 1), dtype=int)))
        snapshots = []

        def save():
            block = (ix, iy, u[1:-1, 1:-1].copy())
            blocks = [block] if cart is None else cart.gather(block, root=root)
            if cart is None or cart.rank == root:
                whole = np.full((nx + 1, ny + 1), 0.33)
                for bx, by, data in blocks:
                    whole[bx : bx + data.shape[0], by : by + data.shape[1]] = data
                snapshots.append(whole)

        save()
        for step in range(1, steps + 1):
            if cart is not None:
                cart.Sendrecv(
                    u[-2, 1:-1].copy(),
                    dest=right,
                    sendtag=10,
                    recvbuf=recv_x,
                    source=left,
                    recvtag=10,
                )
                if left != MPI.PROC_NULL:
                    u[0, 1:-1] = recv_x
                cart.Sendrecv(
                    u[1, 1:-1].copy(),
                    dest=left,
                    sendtag=11,
                    recvbuf=recv_x,
                    source=right,
                    recvtag=11,
                )
                if right != MPI.PROC_NULL:
                    u[-1, 1:-1] = recv_x
                if mode == "grid":
                    cart.Sendrecv(
                        u[1:-1, -2].copy(),
                        dest=top,
                        sendtag=12,
                        recvbuf=recv_y,
                        source=bottom,
                        recvtag=12,
                    )
                    if bottom != MPI.PROC_NULL:
                        u[1:-1, 0] = recv_y
                    cart.Sendrecv(
                        u[1:-1, 1].copy(),
                        dest=bottom,
                        sendtag=13,
                        recvbuf=recv_y,
                        source=top,
                        recvtag=13,
                    )
                    if top != MPI.PROC_NULL:
                        u[1:-1, -1] = recv_y
            advance(u, v, hx, hy, dt)
            u, v = v, u
            if step % 100 == 0 or step == steps:
                finite = bool(np.isfinite(u[1:-1, 1:-1]).all())
                if cart is not None:
                    finite = cart.allreduce(finite, op=MPI.LAND)
                if not finite:
                    raise ValueError(f"Неконечное решение на шаге {step}")
            if step in checkpoints[1:]:
                save()
        if cart is None or cart.rank == root:
            return x, y, np.array(checkpoints) * dt, np.array(snapshots)
        return None
    finally:
        if cart is not None:
            cart.Free()
