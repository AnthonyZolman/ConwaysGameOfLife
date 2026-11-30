import argparse
from email import parser
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

# Globals used by worker processes on POSIX/fork; spawn-safe helpers below
_WORK_GRID = None
_WORK_ROWS = None


def checksum_grid(grid: np.ndarray) -> int:
    """Deterministic 64-bit checksum over the 0/1 grid."""
    arr = np.ascontiguousarray(grid, dtype=np.uint8)
    digest = hashlib.blake2b(arr.tobytes(), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def make_seed(n: int, seed: int = 42, density: float = 0.25) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.random((n, n)) < density).astype(np.uint8)


def verify_patterns() -> None:
    """Check period-2 blinker and diagonal glider (1 cell every 4 steps)."""
    blinker = np.zeros((5, 5), dtype=np.uint8)
    blinker[2, 1:4] = 1
    g1 = step_numpy(blinker)
    g2 = step_numpy(g1)
    assert np.array_equal(g2, blinker), "Blinker failed period-2 check"

    glider = np.zeros((10, 10), dtype=np.uint8)
    glider[0, 1] = 1
    glider[1, 2] = 1
    glider[2, 0:3] = 1
    cur = glider.copy()
    for _ in range(4):
        cur = step_numpy(cur)
    expected = np.roll(np.roll(glider, shift=1, axis=0), shift=1, axis=1)
    assert np.array_equal(cur, expected), "Glider failed 4-step diagonal shift check"
    print("Pattern checks passed: blinker and glider verified.")


# --- Step 1: Pure Python baseline (torus wrap-around, two buffers) ---
def step_python(grid: np.ndarray) -> np.ndarray:
    rows, cols = grid.shape
    src = grid.tolist()
    dst = [[0] * cols for _ in range(rows)]
    for r in range(rows):
        r_up = (r - 1) % rows
        r_dn = (r + 1) % rows
        row_up = src[r_up]
        row_mid = src[r]
        row_dn = src[r_dn]
        for c in range(cols):
            c_lt = (c - 1) % cols
            c_rt = (c + 1) % cols
            neighbors = (
                row_up[c_lt] + row_up[c] + row_up[c_rt]
                + row_mid[c_lt] + row_mid[c_rt]
                + row_dn[c_lt] + row_dn[c] + row_dn[c_rt]
            )
            alive = row_mid[c]
            if neighbors == 3 or (alive == 1 and neighbors == 2):
                dst[r][c] = 1
    return np.array(dst, dtype=np.uint8)


# --- Step 2: Vectorized NumPy stencil with torus padding ---
def step_numpy(grid: np.ndarray) -> np.ndarray:
    padded = np.pad(grid, pad_width=1, mode="wrap")
    neighbors = (
        padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
        + padded[1:-1, :-2]                 + padded[1:-1, 2:]
        + padded[2:, :-2]  + padded[2:, 1:-1]  + padded[2:, 2:]
    )
    born_or_survive = (neighbors == 3) | ((grid == 1) & (neighbors == 2))
    return born_or_survive.astype(np.uint8)


# --- Step 3: Multiprocessing over row strips ---
def _init_worker(padded: np.ndarray) -> None:
    global _WORK_GRID
    _WORK_GRID = padded


def _worker_strip(row_slice: tuple[int, int]) -> tuple[int, int, np.ndarray]:
    r0, r1 = row_slice
    # padded has shape (N + 2, N + 2); output rows r0..r1 correspond to padded[r0+1 : r1+1]
    p = _WORK_GRID
    cur = p[r0 + 1 : r1 + 1, 1:-1]
    neighbors = (
        p[r0 : r1, :-2]     + p[r0 : r1, 1:-1]     + p[r0 : r1, 2:]
        + p[r0 + 1 : r1 + 1, :-2]                  + p[r0 + 1 : r1 + 1, 2:]
        + p[r0 + 2 : r1 + 2, :-2] + p[r0 + 2 : r1 + 2, 1:-1] + p[r0 + 2 : r1 + 2, 2:]
    )
    out = ((neighbors == 3) | ((cur == 1) & (neighbors == 2))).astype(np.uint8)
    return r0, r1, out


def run_multiprocessing(initial: np.ndarray, steps: int, workers: int) -> tuple[np.ndarray, float]:
    n = initial.shape[0]
    grid = initial.copy()
    # Split rows into balanced chunks
    edges = np.linspace(0, n, workers + 1, dtype=int)
    chunks = [(int(edges[i]), int(edges[i + 1])) for i in range(workers) if edges[i + 1] > edges[i]]

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=len(chunks), initializer=_init_worker, initargs=(np.pad(grid, 1, mode="wrap"),)) as pool:
        for _ in range(steps):
            next_grid = np.empty_like(grid)
            for r0, r1, strip in pool.map(_worker_strip, chunks):
                next_grid[r0:r1, :] = strip
            grid = next_grid
            if _ + 1 < steps:
                # Re-initialize padded view for next generation
                pool._adjust_process_count()
                for proc in pool._processes.values():
                    pass
    elapsed = time.perf_counter() - t0
    return grid, elapsed


def run_mp_clean(initial: np.ndarray, steps: int, workers: int) -> tuple[np.ndarray, float]:
    """Clean per-generation pool mapping over row strips with accurate wall timing."""
    n = initial.shape[0]
    grid = initial.copy()
    edges = np.linspace(0, n, workers + 1, dtype=int)
    chunks = [(int(edges[i]), int(edges[i + 1])) for i in range(workers) if edges[i + 1] > edges[i]]

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
        for _ in range(steps):
            padded = np.pad(grid, pad_width=1, mode="wrap")
            # Pass padded slice per chunk to avoid relying on fork-only globals
            tasks = [(padded[r0 : r1 + 2, :], r0, r1) for (r0, r1) in chunks]
            next_grid = np.empty_like(grid)
            for r0, r1, strip in pool.map(_worker_subgrid, tasks):
                next_grid[r0:r1, :] = strip
            grid = next_grid
    elapsed = time.perf_counter() - t0
    return grid, elapsed


def _worker_subgrid(args: tuple[np.ndarray, int, int]) -> tuple[int, int, np.ndarray]:
    sub_pad, r0, r1 = args
    cur = sub_pad[1:-1, 1:-1]
    neighbors = (
        sub_pad[:-2, :-2] + sub_pad[:-2, 1:-1] + sub_pad[:-2, 2:]
        + sub_pad[1:-1, :-2]                   + sub_pad[1:-1, 2:]
        + sub_pad[2:, :-2]  + sub_pad[2:, 1:-1]  + sub_pad[2:, 2:]
    )
    out = ((neighbors == 3) | ((cur == 1) & (neighbors == 2))).astype(np.uint8)
    return r0, r1, out


def benchmark(mode: str, n: int, steps: int, workers: int, seed: int) -> None:
    grid = make_seed(n, seed=seed)
    t0 = time.perf_counter()

    if mode == "python":
        cur = grid.copy()
        for _ in range(steps):
            cur = step_python(cur)
        elapsed = time.perf_counter() - t0
    elif mode == "numpy":
        cur = grid.copy()
        for _ in range(steps):
            cur = step_numpy(cur)
        elapsed = time.perf_counter() - t0
    elif mode == "mp":
        cur, elapsed = run_mp_clean(grid, steps=steps, workers=workers)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    total_cell_updates = n * n * steps
    cells_per_sec = total_cell_updates / elapsed if elapsed > 0 else float("inf")
    # 1 byte read + 1 byte written per cell per step (ignoring halo overhead)
    gib_moved = (total_cell_updates * 2) / (1024 ** 3)
    gib_per_sec = gib_moved / elapsed if elapsed > 0 else float("inf")

    print(
        f"mode={mode:6s} | N={n} | steps={steps} | workers={workers} | "
        f"time={elapsed:.4f}s | cells/s={cells_per_sec:.3e} | "
        f"approx_traffic={gib_per_sec:.3f} GiB/s | checksum={checksum_grid(cur)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Conway's Game of Life (Python/NumPy/MP)")
    parser.add_argument("--mode", choices=["python", "numpy", "mp"], default="numpy")
    parser.add_argument("-N", "--size", type=int, default=512)
    parser.add_argument("-k", "--steps", type=int, default=50)
    parser.add_argument("-w", "--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--viz", action="store_true", help="Print ASCII frames to terminal")
    parser.add_argument("--save-anim", metavar="FILE", default=None, help="Save GIF animation (e.g. life.gif)")
    parser.add_argument("--fps", type=int, default=12, help="Frames per second for --save-anim")
    parser.add_argument("--delay", type=float, default=0.08, help="Seconds between frames for --viz")
    args = parser.parse_args()

    if args.check:
        verify_patterns()
    benchmark(args.mode, args.size, args.steps, args.workers, args.seed)

    if args.viz:
        cur = make_seed(args.size, seed=args.seed)
        print_ascii(cur, 0)
        for step_idx in range(1, args.steps + 1):
            cur = step_numpy(cur) if args.mode != "python" else step_python(cur)
            time.sleep(args.delay)
            print_ascii(cur, step_idx)
        return

    if args.save_anim:
        init_grid = make_seed(args.size, seed=args.seed)
        save_animation(init_grid, steps=args.steps, mode=args.mode, out_path=args.save_anim, fps=args.fps)
        return

def print_ascii(grid: np.ndarray, step_idx: int) -> None:
    """Print a compact ASCII frame to the terminal."""
    rows, cols = grid.shape
    lines = [f"--- Step {step_idx} ---"]
    for r in range(rows):
        lines.append("".join("#" if grid[r, c] else "." for c in range(cols)))
    print("\n".join(lines), flush=True)


def save_animation(initial: np.ndarray, steps: int, mode: str, out_path: str = "life.gif", fps: int = 12) -> None:
    """Render steps to a GIF using Matplotlib (keep out of benchmark timing)."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    frames = [initial.copy()]
    cur = initial.copy()
    for _ in range(steps):
        if mode == "python":
            cur = step_python(cur)
        else:
            cur = step_numpy(cur)
        frames.append(cur.copy())

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.axis("off")
    img = ax.imshow(frames[0], cmap="binary", interpolation="nearest")
    title = ax.set_title(f"Step 0 / {steps}")

    def update(frame_idx: int):
        img.set_data(frames[frame_idx])
        title.set_text(f"Step {frame_idx} / {steps}")
        return [img, title]

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000 // fps, blit=True)
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"Saved animation to {out_path}")


if __name__ == "__main__":
    main()