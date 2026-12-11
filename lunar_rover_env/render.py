"""Top-down rendering from a mission layout and detached simulator snapshots."""
import json
from collections.abc import Callable
from colorsys import hsv_to_rgb
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import GifImagePlugin, Image, ImageDraw, ImageFont
from .env import Action, Environment
from .types import Frame, Observation

# Fill and edge colors for undiscovered and discovered portions of a hazard.
ROCK = (("#080a0c", "#51565a"), ("#24272a", "#f1f3f4"))
CRATER = (("#383c40", "#555a60"), ("#969696", "#f1f3f4"))

Policy = Callable[[Environment, dict[int, Observation]], dict[int, Action]]


def rover_name(i: int) -> str:
    return chr(65 + i) if i < 26 else f"R{i + 1}"


class Renderer:
    """Capture static mission geometry once. draw(frame) reads only the supplied snapshot."""

    def __init__(self, env: Environment):
        self.scenario = env.scenario
        self.settings = env.cfg
        self.labels = env.labels.copy()
        self.assignment = env.assignment.copy()
        self.scale = min(728 / self.scenario.width, 392 / self.scenario.height)
        self.map_size = (
            max(1, round(self.scenario.width * self.scale)),
            max(1, round(self.scenario.height * self.scale)),
        )
        self.size = (800, 585 + 76 * ((env.n - 1) // 7))
        colors = [(238, 157, 79), (86, 185, 179), (165, 149, 223)]
        for i in range(3, env.n):
            colors.append(
                tuple(
                    round(255 * v) for v in hsv_to_rgb(i * 0.618033989 % 1, 0.55, 0.94)
                )
            )
        self.colors = colors
        self.shades = (np.array([0.26, 0.84])[:, None, None] * colors).astype(np.uint8)
        self.hazard_layers = []
        for field, disks, (low, high) in (
            ("occupied", self.scenario.rocks, ROCK),
            ("observed", self.scenario.craters, CRATER),
        ):
            if not disks:
                continue
            dim_layer = Image.new("RGBA", self.size)
            bright_layer = Image.new("RGBA", self.size)
            dim = ImageDraw.Draw(dim_layer)
            bright = ImageDraw.Draw(bright_layer)
            for x, y, r in disks:
                a, b = self.xy((x, y))
                r *= self.scale
                box = (a - r, b - r, a + r, b + r)
                bright.ellipse(box, fill=high[0], outline=high[1])
                dim.ellipse(box, fill=low[0], outline=low[1])
            self.hazard_layers.append(
                (field, dim_layer, bright_layer, bright_layer.getchannel("A"))
            )

    def xy(self, position):
        return (
            36 + position[0] * self.scale,
            50 + self.map_size[1] - position[1] * self.scale,
        )

    def overview(self) -> Image.Image:
        """Full initial layout for a human viewer, independent of mission progress."""
        shape = self.labels.shape
        n = len(self.assignment)
        frame = Frame(
            time=0,
            poses=np.asarray(self.scenario.starts),
            links=np.eye(n + 1, dtype=bool),
            queues=(0,) * n,
            observed=np.zeros(shape, bool),
            occupied=np.ones(shape, bool),
            delivered=0,
        )
        return self._draw(frame, None, overview=True)

    def draw(self, frame: Frame, trail: Image.Image | None = None) -> Image.Image:
        return self._draw(frame, trail, overview=False)

    def _draw(
        self, frame: Frame, trail: Image.Image | None, *, overview: bool
    ) -> Image.Image:
        im = Image.new("RGB", self.size, "#14202d")
        d = ImageDraw.Draw(im)

        def label(x, y, value, size=16, color="#eef1ee"):
            d.text((x, y), value, fill=color, font=ImageFont.load_default(size=size))

        label(36, 10, "Starting layout" if overview else "Multi-rover exploration", 23)
        if not overview:
            label(575, 16, f"Time   {frame['time']:.3f} / {self.settings.T} s")
        known = frame["observed"]
        raster = self.shades[known.astype(int), self.labels]
        im.paste(
            Image.fromarray(raster[::-1]).resize(
                self.map_size, Image.Resampling.NEAREST
            ),
            (36, 50),
        )
        for field, dim, bright, footprint in self.hazard_layers:
            layer = bright
            if not overview:
                visibility = Image.new("L", self.size)
                visibility.paste(
                    Image.fromarray(frame[field][::-1])
                    .resize(self.map_size, Image.Resampling.NEAREST)
                    .convert("L"),
                    (36, 50),
                )
                layer = Image.composite(bright, dim, visibility)
            im.paste(layer, mask=footprint)
        if trail is not None:
            im.paste(trail, mask=trail.getchannel("A"))
        nodes = np.vstack((frame["poses"][:, :2], self.scenario.lander))
        for i, j in zip(*np.where(np.triu(frame["links"], 1))):
            d.line((self.xy(nodes[i]), self.xy(nodes[j])), fill="#b4ff8d", width=3)
        for i, p in enumerate(nodes):
            a, b = self.xy(p)
            if i == len(self.assignment):
                d.rectangle((a - 7, b - 7, a + 7, b + 7), fill="white")
                label(a - 3, b - 8, "L", 12, "#14202d")
            else:
                radius = self.settings.radius * self.scale
                d.ellipse(
                    (a - radius, b - radius, a + radius, b + radius),
                    fill=self.colors[self.assignment[i]],
                    outline="white",
                )
                label_pos = (a, b - radius - 2)
                if overview:
                    side = -1 if p[0] < self.scenario.lander[0] else 1
                    label_pos = (a + side * (radius + 7), b + 5)
                d.text(
                    label_pos,
                    rover_name(i),
                    anchor="mb",
                    fill="white",
                    stroke_width=1,
                    stroke_fill="#14202d",
                    font=ImageFont.load_default(size=12),
                )
        if overview:
            label(36, 451, "Region", 19)
        else:
            label(
                36,
                451,
                f"Coverage   {known.mean():.1%}   [target {self.settings.f:.0%}]",
                19,
            )
            label(545, 451, f"Delivered packets   {frame['delivered']}", 19)
        for i, region in enumerate(self.assignment):
            row, col = divmod(i, 7)
            spacing = min(132, 660 // min(len(self.assignment), 7)) if overview else 88
            x, y = 120 + spacing * col, 486 + 76 * row
            group = "Sub-region" if overview else "Region"
            label(x - 7, y, f"{group} {rover_name(i)}", 14)
            for status, title in enumerate(
                ("Assigned",) if overview else ("Unknown", "Observed")
            ):
                line = y + 22 + status * 17
                if col == 0:
                    label(36, line - 2, title, 13)
                d.rectangle(
                    (x, line, x + 28, line + 10),
                    fill=tuple(self.shades[status, region]),
                    outline="#87929e",
                )
        y = self.size[1] - 20
        if not overview:
            d.line((36, y, 62, y), fill="#b4ff8d", width=3)
            label(70, y - 9, "Radio link", 14)
        for x, style, title, status in (
            (180, ROCK, "Rock", "unseen / seen"),
            (390, CRATER, "Crater", "unmapped / mapped"),
        ):
            low, high = style
            if not overview:
                d.rectangle((x, y - 6, x + 12, y + 6), fill=low[0], outline=low[1])
                x += 15
            d.rectangle((x, y - 6, x + 12, y + 6), fill=high[0], outline=high[1])
            label(x + 20, y - 9, title if overview else f"{title}: {status}", 14)
        d.rectangle((631, y - 6, 644, y + 6), fill="white")
        label(653, y - 9, "Lander", 14)
        return im


def _write_frame(stream, frame, duration):
    """Write a complete GIF frame with a local palette, using Pillow's GIF encoder."""
    if stream.tell() == 0:
        header, _ = GifImagePlugin.getheader(frame, info={"loop": 0, "optimize": False})
        stream.writelines(header)
    stream.writelines(
        GifImagePlugin.getdata(frame, duration=duration, include_color_table=True)
    )


def write_replay(
    env: Environment,
    policy: Policy,
    output: Path | str,
    *,
    seed: int | None = None,
    substep_speed: float = 1.0,
    timestep_speed: float = 1.0,
    substep_stride: int = 1,
) -> None:
    """Export the initial layout, two timed GIFs, and the event trace. Speeds are playback multipliers."""
    output = Path(output)
    if not isinstance(substep_stride, int) or substep_stride < 1:
        raise ValueError("substep_stride must be a positive integer")
    if not (
        0 < substep_speed <= 100 * substep_stride / env.cfg.substeps
        and 0 < timestep_speed <= 100
    ):
        raise ValueError(
            "Choose positive playback rates with frame intervals of at least 10 ms"
        )
    output.mkdir(parents=True, exist_ok=True)
    obs = env.reset(seed=seed)
    renderer = Renderer(env)
    trail = Image.new("RGBA", renderer.size)
    brush = ImageDraw.Draw(trail)
    previous = env.poses.copy()
    with TemporaryDirectory(dir=output) as temporary:
        directory = Path(temporary)
        renderer.overview().save(directory / "layout.png")
        with ExitStack() as stack:
            fine = stack.enter_context((directory / "substeps.gif").open("wb"))
            coarse = stack.enter_context((directory / "timesteps.gif").open("wb"))
            trace = stack.enter_context(
                (directory / "trace.json").open("w", encoding="utf8")
            )

            def record(frame, index, boundary):
                nonlocal previous
                for i, (a, b) in enumerate(zip(previous, frame["poses"])):
                    brush.line(
                        (renderer.xy(a), renderer.xy(b)),
                        fill=renderer.colors[renderer.assignment[i]],
                        width=2,
                    )
                previous = frame["poses"]
                count = env.cfg.substeps
                end = count * env.cfg.T
                final = index == end
                sample = index % substep_stride == 0 or final
                if not (boundary or sample):
                    return
                image = renderer.draw(frame, trail).convert(
                    "P", palette=Image.Palette.ADAPTIVE, colors=128
                )
                if sample:
                    timescale = 100 / (count * substep_speed)
                    until = min(index + substep_stride, end)
                    delay = max(
                        10, 10 * (round(until * timescale) - round(index * timescale))
                    )
                    _write_frame(fine, image, 1500 if final else delay)
                if boundary:
                    timestep = index // count
                    delay = 10 * (
                        round((timestep + 1) * 100 / timestep_speed)
                        - round(timestep * 100 / timestep_speed)
                    )
                    _write_frame(coarse, image, 1500 if final else delay)

            record(env.snapshot(), 0, True)
            trace.write("[\n")
            for t in range(env.cfg.T):
                obs, _, done, info = env.step(policy(env, obs), record_substeps=True)
                for k, frame in enumerate(info.pop("substeps"), 1):
                    record(frame, t * env.cfg.substeps + k, False)
                record(env.snapshot(), env.t * env.cfg.substeps, True)
                json.dump({**info, "links": info["links"].astype(int).tolist()}, trace)
                trace.write("\n" if done else ",\n")
            trace.write("]\n")
            for stream in (coarse, fine):
                stream.write(b";")
        for path in directory.iterdir():
            path.replace(output / path.name)
