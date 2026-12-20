"""Draw the README's figure and the docs site's logo from real mipx solves.

Run it from the repository root, with the bindings built from the checkout:

    uv run python docs/figures/make_figure.py

It writes next to itself, one file per colour mode, `integer-program-light.svg`
and `integer-program-dark.svg`: the LP relaxation of INSTANCE, its integer
points, both optima, and the Chvatal-Gomory cut that separates them. The site's
`logo-light.svg`, `logo-dark.svg` and `favicon.svg` are the same polygon, cut
and integer optimum, without grid or text. Every position comes from a solve, so
INSTANCE can change without touching this script, as long as it keeps two
integer columns with lower bound 0. make_card.py then redraws the link cards.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import mipx

HERE = Path(__file__).resolve().parent
INSTANCE = HERE / "two_variables.lp"

Point = tuple[float, float]


@dataclass(frozen=True)
class Palette:
    """Colours of one mode; `accent` is also docs/conf.py's."""

    accent: str
    ink: str
    faded: str


LIGHT = Palette(accent="#0369a1", ink="#111827", faded="#6b7280")
DARK = Palette(accent="#38bdf8", ink="#f3f4f6", faded="#9ca3af")


@dataclass(frozen=True)
class Cut:
    """The inequality `normal` . x <= rhs."""

    normal: tuple[int, int]
    rhs: int

    def excess(self, p: Point) -> float:
        """The distance of `p` beyond the cut's line, negative on its valid side."""
        a, b = self.normal
        return (a * p[0] + b * p[1] - self.rhs) / math.hypot(a, b)


@dataclass(frozen=True)
class Scene:
    """What the figure shows, in the model's coordinates."""

    polygon: list[Point]
    integer_points: list[tuple[int, int]]
    lp_optimum: Point
    integer_optimum: Point
    cut: Cut


def maximize(direction: Point) -> Point:
    """The maximiser of `direction` over the LP relaxation, a vertex of it."""
    lp = mipx.read_model(str(INSTANCE))
    lp.sense = mipx.Sense.Maximize
    lp.obj = list(direction)
    x1, x2 = solve_lp(lp)
    return (x1, x2)


def solve_lp(lp: mipx.LpProblem) -> list[float]:
    solver = mipx.DualSimplexSolver()
    solver.load(lp)
    solver.solve()
    if solver.get_status() != mipx.Status.Optimal:
        raise SystemExit(f"{INSTANCE.name}: LP ended {solver.get_status()}")
    return list(solver.get_primal_values())


def lp_polygon() -> list[Point]:
    """The LP relaxation's vertices, anticlockwise: its maximisers all around."""
    vertices: list[Point] = []
    for step in range(720):
        angle = math.pi * step / 360
        p = maximize((math.cos(angle), math.sin(angle)))
        if all(math.dist(p, q) > 1e-6 for q in vertices):
            vertices.append(p)
    return vertices


def is_feasible(point: tuple[int, int]) -> bool:
    lp = mipx.read_model(str(INSTANCE))
    lp.col_lower = [float(v) for v in point]
    lp.col_upper = [float(v) for v in point]
    solver = mipx.DualSimplexSolver()
    solver.load(lp)
    solver.solve()
    return bool(solver.get_status() == mipx.Status.Optimal)


def deepest_cut(lp_optimum: Point) -> Cut:
    """The Chvatal-Gomory cut with coefficients up to 3 that cuts deepest.

    The maximum of an integer direction over the LP relaxation, rounded down,
    bounds that direction over the integer points.
    """
    cuts = []
    for a in range(4):
        for b in range(4):
            if math.gcd(a, b) != 1:
                continue
            x1, x2 = maximize((a, b))
            cuts.append(Cut((a, b), math.floor(a * x1 + b * x2 + 1e-9)))
    cut = max(cuts, key=lambda c: c.excess(lp_optimum))
    if cut.excess(lp_optimum) <= 1e-6:
        raise SystemExit(f"{INSTANCE.name}: no cut separates the LP optimum")
    return cut


def solve_scene() -> Scene:
    model = mipx.read_model(str(INSTANCE))
    if model.num_cols != 2:
        raise SystemExit(f"{INSTANCE.name}: {model.num_cols} columns, the figure needs 2")
    integer = (mipx.VarType.Integer, mipx.VarType.Binary)
    if any(t not in integer for t in model.col_type) or any(model.col_lower):
        raise SystemExit(f"{INSTANCE.name}: the figure needs integer columns from 0")
    x1, x2 = solve_lp(model)
    mip = mipx.MipSolver()
    mip.set_verbose(False)
    mip.load(model)
    result = mip.solve()
    if result.status != mipx.Status.Optimal:
        raise SystemExit(f"{INSTANCE.name}: MIP ended {result.status}")
    y1, y2 = result.solution
    polygon = lp_polygon()
    width = math.floor(max(p[0] for p in polygon) + 1e-9)
    height = math.floor(max(p[1] for p in polygon) + 1e-9)
    grid = [(i, j) for i in range(width + 1) for j in range(height + 1)]
    points = [p for p in grid if is_feasible(p)]
    cut = deepest_cut((x1, x2))
    if any(cut.excess(p) > 1e-9 for p in points):
        raise SystemExit(f"{INSTANCE.name}: {cut} removes an integer point")
    return Scene(
        polygon=polygon,
        integer_points=points,
        lp_optimum=(x1, x2),
        integer_optimum=(round(y1), round(y2)),
        cut=cut,
    )


UNIT = 80.0
LEFT, RIGHT, TOP, BOTTOM = 34.0, 60.0, 18.0, 34.0
FONT = 'font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif"'


@dataclass(frozen=True)
class Frame:
    """Maps the model's coordinates onto the canvas, x2 pointing up."""

    columns: float
    rows: float
    unit: float = UNIT
    left: float = LEFT
    right: float = RIGHT
    top: float = TOP
    bottom: float = BOTTOM

    @property
    def width(self) -> float:
        return self.left + self.columns * self.unit + self.right

    @property
    def height(self) -> float:
        return self.top + self.rows * self.unit + self.bottom

    def __call__(self, p: Point) -> Point:
        return (self.left + p[0] * self.unit, self.top + (self.rows - p[1]) * self.unit)


def polygon(frame: Frame, points: list[Point], style: str) -> str:
    at = " ".join(f"{x:.1f},{y:.1f}" for x, y in map(frame, points))
    return f'<polygon points="{at}" {style}/>'


def line(frame: Frame, ends: tuple[Point, Point], style: str) -> str:
    (x1, y1), (x2, y2) = map(frame, ends)
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" {style}/>'


def circle(frame: Frame, p: Point, r: float, style: str) -> str:
    x, y = frame(p)
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" {style}/>'


def text(at: Point, content: str, color: str, anchor: str = "start") -> str:
    return (
        f'<text x="{at[0]:.1f}" y="{at[1]:.1f}" fill="{color}" {FONT} font-size="17" '
        f'text-anchor="{anchor}">{content}</text>'
    )


def clip(points: list[Point], cut: Cut) -> list[Point]:
    """The part of the polygon that satisfies the cut."""
    kept: list[Point] = []
    for p, q in zip(points, points[1:] + points[:1], strict=True):
        before, after = cut.excess(p), cut.excess(q)
        if before <= 0:
            kept.append(p)
        if before * after < 0:
            t = before / (before - after)
            kept.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return kept


def cut_line(frame: Frame, cut: Cut) -> tuple[Point, Point]:
    """The cut's line across the canvas's grid."""
    (a, b), r = cut.normal, cut.rhs
    box = [(0.0, 0.0), (frame.columns, 0.0), (frame.columns, frame.rows), (0.0, frame.rows)]
    ends: list[Point] = []
    for p, q in zip(box, box[1:] + box[:1], strict=True):
        before, after = a * p[0] + b * p[1] - r, a * q[0] + b * q[1] - r
        if (before < 0) != (after < 0):
            t = before / (before - after)
            ends.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return (ends[0], ends[1])


def inequality(cut: Cut) -> str:
    """The cut as text, such as x₁ + 2x₂ ≤ 7."""
    terms = [
        f"{'' if a == 1 else a}{name}"
        for a, name in zip(cut.normal, ("x₁", "x₂"), strict=True)
        if a
    ]
    return f"{' + '.join(terms)} ≤ {cut.rhs}"


def draw(scene: Scene, pal: Palette) -> str:
    columns = math.floor(max(p[0] for p in scene.polygon)) + 1
    rows = math.floor(max(p[1] for p in scene.polygon)) + 1
    frame = Frame(columns, rows)
    grid = [(i, j) for i in range(columns + 1) for j in range(rows + 1)]
    ends = cut_line(frame, scene.cut)
    upper = frame(max(ends, key=lambda p: p[1]))
    lp, best = frame(scene.lp_optimum), frame(scene.integer_optimum)
    axis = f'stroke="{pal.faded}" stroke-width="1" stroke-opacity="0.6"'
    body = [
        line(frame, ((0, 0), (frame.columns, 0)), axis),
        line(frame, ((0, 0), (0, frame.rows)), axis),
        polygon(frame, scene.polygon, f'fill="{pal.accent}" fill-opacity="0.08"'),
        polygon(frame, clip(scene.polygon, scene.cut), f'fill="{pal.accent}" fill-opacity="0.16"'),
        polygon(
            frame,
            scene.polygon,
            f'fill="none" stroke="{pal.accent}" stroke-width="2" stroke-linejoin="round"',
        ),
        line(frame, ends, f'stroke="{pal.ink}" stroke-width="2" stroke-dasharray="7 5"'),
        *(
            circle(frame, p, 3, f'fill="{pal.faded}" fill-opacity="0.45"')
            for p in grid
            if p not in scene.integer_points
        ),
        *(circle(frame, p, 4.5, f'fill="{pal.accent}"') for p in scene.integer_points),
        circle(frame, scene.integer_optimum, 10, f'fill="{pal.accent}"'),
        circle(frame, scene.lp_optimum, 7, f'fill="none" stroke="{pal.ink}" stroke-width="2.5"'),
        text((best[0] + 16, best[1] - 10), "integer optimum", pal.accent),
        text((lp[0] + 14, lp[1] + 6), "LP optimum", pal.ink),
        text((upper[0] + 58, upper[1] + 44), f"cut {inequality(scene.cut)}", pal.ink),
        text((LEFT + frame.columns * UNIT, frame.height - 10), "x₁", pal.faded, "middle"),
        text((LEFT - 12, TOP + 8), "x₂", pal.faded, "end"),
    ]
    return svg(frame, "An integer program, its LP relaxation and a cut", body)


def svg(frame: Frame, title: str, body: list[str]) -> str:
    w, h = f"{frame.width:.0f}", f"{frame.height:.0f}"
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img">',
            f"<title>{title}</title>",
            *body,
            "</svg>",
            "",
        ]
    )


def extent(scene: Scene) -> Point:
    """The width and height of the LP relaxation, which starts at the origin."""
    return (max(p[0] for p in scene.polygon), max(p[1] for p in scene.polygon))


def draw_logo(scene: Scene, pal: Palette) -> str:
    """The polygon, the cut and the integer optimum, for the top of the sidebar."""
    columns, rows = extent(scene)
    frame = Frame(columns, rows, unit=128 / columns, left=10, right=10, top=10, bottom=10)
    join = 'stroke-linejoin="round"'
    body = [
        polygon(frame, clip(scene.polygon, scene.cut), f'fill="{pal.accent}" fill-opacity="0.25"'),
        polygon(frame, scene.polygon, f'fill="none" stroke="{pal.accent}" stroke-width="6" {join}'),
        line(
            frame,
            cut_line(frame, scene.cut),
            f'stroke="{pal.ink}" stroke-width="5" stroke-dasharray="11 8" stroke-linecap="round"',
        ),
        circle(frame, scene.integer_optimum, 10, f'fill="{pal.ink}"'),
    ]
    return svg(frame, "mipx", body)


def draw_favicon(scene: Scene) -> str:
    """The mark in white on a tile, which reads at 16 px in either mode."""
    columns, rows = extent(scene)
    unit = 48 / max(columns, rows)
    side, above = (64 - columns * unit) / 2, (64 - rows * unit) / 2
    frame = Frame(columns, rows, unit=unit, left=side, right=side, top=above, bottom=above)
    body = [
        f'<rect width="64" height="64" rx="12" fill="{LIGHT.accent}"/>',
        polygon(frame, scene.polygon, 'fill="#ffffff" fill-opacity="0.4"'),
        polygon(frame, clip(scene.polygon, scene.cut), 'fill="#ffffff"'),
        circle(
            frame,
            scene.integer_optimum,
            10,
            f'fill="{DARK.accent}" stroke="{LIGHT.accent}" stroke-width="4"',
        ),
    ]
    return svg(frame, "mipx", body)


def main() -> None:
    scene = solve_scene()
    for mode, pal in (("light", LIGHT), ("dark", DARK)):
        (HERE / f"integer-program-{mode}.svg").write_text(draw(scene, pal))
        (HERE / f"logo-{mode}.svg").write_text(draw_logo(scene, pal))
    (HERE / "favicon.svg").write_text(draw_favicon(scene))
    x1, x2 = scene.lp_optimum
    print(f"LP optimum ({x1:.3f}, {x2:.3f}), integer optimum {scene.integer_optimum}")
    print(f"cut {inequality(scene.cut)}, {len(scene.integer_points)} integer points")


if __name__ == "__main__":
    main()
