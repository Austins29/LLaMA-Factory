"""Thin wrapper around ai2thor's Controller.

Everything that touches the simulator goes through this class so that

  * the rendering backend can be switched with one argument (cpu / gpu),
  * every captured frame is bound to the pose it was taken at, and
  * step 4 (closed-loop evaluation) can import the exact same success check.

Run inside WSL with ai2thor==4.3.0. GALLIUM_DRIVER must be set before the Unity
process starts, so SimEnv applies it in __init__ rather than in the shell.
"""

import os

import numpy as np

import constants as C


def _apply_backend(backend):
    """gpu -> Mesa's D3D12 driver (renders on the RTX 4060, ~5-8x faster).
    cpu -> llvmpipe software rasteriser, the safe fallback.

    Measured on this machine: the two backends differ by ~1/255 mean absolute
    pixel error over 4 headings, so both produce interchangeable training images.
    """
    if backend == "gpu":
        os.environ["GALLIUM_DRIVER"] = "d3d12"
    elif backend == "cpu":
        os.environ.pop("GALLIUM_DRIVER", None)
    else:
        raise ValueError("backend must be 'cpu' or 'gpu', got %r" % backend)


def planar_dist(a, b):
    """Distance on the floor plane between two {x,y,z} dicts."""
    return float(np.hypot(a["x"] - b["x"], a["z"] - b["z"]))


def pose_of(event):
    """The *actual* pose reported by the simulator, not the requested one."""
    agent = event.metadata["agent"]
    return {
        "x": agent["position"]["x"],
        "y": agent["position"]["y"],
        "z": agent["position"]["z"],
        "yaw": agent["rotation"]["y"],
        "horizon": agent["cameraHorizon"],
    }


def find_object(event, object_id):
    for obj in event.metadata["objects"]:
        if obj["objectId"] == object_id:
            return obj
    return None


def is_success(event, goal_object_id, max_dist=C.SUCCESS_DIST):
    """Planar-distance success check. Must stay identical to step 4's version.

    Deliberately does not use visibility: visibility depends on field of view and
    would make the label depend on rendering quirks.
    """
    goal = find_object(event, goal_object_id)
    if goal is None:
        return False
    agent = event.metadata["agent"]["position"]
    return planar_dist(agent, goal["position"]) <= max_dist


def goal_visible(event, goal_object_id):
    goal = find_object(event, goal_object_id)
    return bool(goal and goal.get("visible", False))


class RenderFailure(RuntimeError):
    """The renderer returned a frame that is not a real image (TV static / black).

    Mesa's D3D12 backend loses the device after long Unity sessions and emits
    half-corrupted frames while every metadata field still looks valid. Without
    this check the garbage gets written to disk silently and poisons the dataset.

    The offending frame rides along on the exception so the generator can dump it
    for inspection instead of guessing what tripped the filter.
    """

    def __init__(self, message, frame=None):
        super().__init__(message)
        self.frame = frame


# --------------------------------------------------------------- frame QC
# A whole-image metric cannot separate "legitimate flat wall" from "half of the
# frame is TV static": measured on real samples, a uniform beige wall scores
# ratio 0.565 while a half-corrupted frame scores 0.535. What does separate them
# is brightness std, so the check is per tile and needs BOTH conditions:
#
#   legal flat wall : every tile std ~2.0-2.5   -> nothing flagged
#   half static     : 32/64 tiles std 56-72 and ratio 0.8-1.3 -> 50% flagged
#   full static     : all tiles std ~65, ratio ~1.1 -> 100% flagged
TILE_GRID = 8
TILE_STD_LIMIT = 12.0      # below this a tile is just flat colour, not noise
TILE_NOISE_LIMIT = 0.8     # neighbouring-pixel difference / std
MIN_BAD_REGION = 8         # contiguous corrupted tiles that count as corruption
MAX_BAD_TILE_FRAC = 0.5    # guard against scattered (checkerboard) corruption


def _tile_mask(frame, grid=TILE_GRID):
    """Boolean (grid, grid) mask of tiles that look like signal-free noise."""
    g = frame.mean(axis=2).astype(np.float32)
    h, w = g.shape
    th, tw = h // grid, w // grid
    if th < 2 or tw < 2:
        return None
    blocks = (g[:th * grid, :tw * grid]
              .reshape(grid, th, grid, tw)
              .transpose(0, 2, 1, 3)
              .reshape(grid * grid, th, tw))
    stds = blocks.std(axis=(1, 2))
    rh = np.abs(np.diff(blocks, axis=2)).mean(axis=(1, 2)) / (stds + 1e-6)
    rv = np.abs(np.diff(blocks, axis=1)).mean(axis=(1, 2)) / (stds + 1e-6)
    mask = (stds > TILE_STD_LIMIT) & (rh > TILE_NOISE_LIMIT) & (rv > TILE_NOISE_LIMIT)
    return mask.reshape(grid, grid)


def _largest_region(mask):
    """Size of the biggest 4-connected cluster of flagged tiles."""
    grid = mask.shape[0]
    seen = np.zeros_like(mask)
    best = 0
    for i in range(grid):
        for j in range(grid):
            if not mask[i, j] or seen[i, j]:
                continue
            stack = [(i, j)]
            seen[i, j] = True
            n = 0
            while stack:
                a, b = stack.pop()
                n += 1
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    x, y = a + da, b + db
                    if 0 <= x < grid and 0 <= y < grid and mask[x, y] and not seen[x, y]:
                        seen[x, y] = True
                        stack.append((x, y))
            best = max(best, n)
    return best


def analyse_frame(frame):
    """-> (defect_reason_or_None, n_bad_tiles, n_tiles, largest_bad_region).

    Corruption from a lost GPU/present buffer always wipes a *contiguous block*
    of the framebuffer (in practice the bottom half). Real high-frequency detail
    that trips the per-tile test - stucco ceilings, book spines, curtain folds -
    only ever lights up one or two isolated tiles. Measured on real samples:

        stucco ceiling : 2 bad tiles, largest region 2
        half corrupted : 32 bad tiles, largest region 32
        full static    : 64 bad tiles, largest region 64
    """
    if frame is None:
        return "no_frame", 0, 1, 0
    if frame.shape[0] < 8 or frame.shape[1] < 8:
        return "tiny_frame", 0, 1, 0
    if float(frame.mean()) < 3.0:
        return "black_frame", 0, 1, 0
    mask = _tile_mask(frame)
    if mask is None:
        return "tiny_frame", 0, 1, 0
    bad = int(mask.sum())
    total = int(mask.size)
    region = _largest_region(mask)
    if region >= MIN_BAD_REGION or bad / float(total) >= MAX_BAD_TILE_FRAC:
        return "static_noise", bad, total, region
    return None, bad, total, region


class SimEnv:
    def __init__(self, scene, backend="cpu", image_size=C.IMAGE_SIZE):
        self.image_size = image_size
        self.backend = backend
        self.scene = scene
        self._reachable = {}
        self._graph = {}
        self.last_bad_frac = 0.0
        self.controller = self._make_controller(scene)

    def _make_controller(self, scene):
        from ai2thor.controller import Controller

        _apply_backend(self.backend)
        return Controller(
            scene=scene,
            width=self.image_size,
            height=self.image_size,
            gridSize=C.GRID_SIZE,
            rotateStepDegrees=C.ROTATE_DEG,
            snapToGrid=True,
            renderDepthImage=False,
            renderInstanceSegmentation=False,
            visibilityDistance=C.VISIBILITY_DIST,
            server_timeout=300,  # first cold start took ~112 s here
        )

    def restart(self, scene=None):
        """Replace the Unity process with a fresh one; reachable caches survive.

        Long Unity sessions leak GPU state, so the batch generator restarts
        periodically and after every render failure instead of trusting one
        process for an hour.
        """
        scene = scene or self.scene
        try:
            self.controller.stop()
        except Exception:
            pass
        self.controller = self._make_controller(scene)
        self.scene = scene
        return self.controller.last_event

    # ------------------------------------------------------------------ control
    def reset(self, scene):
        if scene != self.scene:
            self.scene = scene
            return self.controller.reset(scene=scene)
        return self.controller.step(action="NoOp")

    def step(self, action, **kwargs):
        return self.controller.step(action=action, **kwargs)

    def teleport(self, pose):
        """Force the agent to an exact pose. Returns the resulting event."""
        return self.controller.step(
            action="Teleport",
            position={"x": pose["x"], "y": pose["y"], "z": pose["z"]},
            rotation={"x": 0, "y": pose["yaw"], "z": 0},
            horizon=pose.get("horizon", C.HORIZON),
        )

    def stop(self):
        try:
            self.controller.stop()
        except Exception:
            pass

    # ------------------------------------------------------------------- frames
    def capture(self, event=None):
        """Return (rgb_uint8, pose). Never returns a frame without its pose.

        Raises RenderFailure on a black or static-noise frame, so corrupted
        renders can never reach the dataset.
        """
        event = event or self.controller.last_event
        if event.frame is None:
            raise RenderFailure("event has no frame; is renderImage disabled?")
        frame = np.asarray(event.frame, dtype=np.uint8)
        defect, bad, total, region = analyse_frame(frame)
        if defect:
            raise RenderFailure(
                "%s (%d/%d tiles, largest region %d, mean=%.1f, scene=%s)"
                % (defect, bad, total, region, float(frame.mean()), self.scene),
                frame=frame)
        self.last_bad_frac = bad / float(total)
        return frame, pose_of(event)

    # ------------------------------------------------------------------- graphs
    def reachable_positions(self, scene=None):
        scene = scene or self.scene
        if scene not in self._reachable:
            if scene != self.scene:
                self.reset(scene)
            event = self.controller.step(action="GetReachablePositions")
            self._reachable[scene] = event.metadata["actionReturn"]
        return self._reachable[scene]

    def graph(self, scene=None):
        from nav_graph import build_graph

        scene = scene or self.scene
        if scene not in self._graph:
            self._graph[scene] = build_graph(self.reachable_positions(scene))
        return self._graph[scene]
