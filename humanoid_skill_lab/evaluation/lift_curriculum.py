"""Predeclared physical acceptance panels. No case metadata enters skill inference."""
from dataclasses import asdict, dataclass
from itertools import product

OBJECTS = ("apple", "orange", "can", "carton", "banana")
TRANSFER = ("coastal", "urban", "japanese_modern")
DEVELOPMENT = ((0, 0), (25, 30))
# Forward and lateral fixture displacements in mm, relative to the tabletop setup.
QUALIFICATION = ((-31, -36), (-26, 37), (27, -34), (31, 33))
THRESHOLD = {"office": 90, "transfer": 85}


@dataclass(frozen=True)
class Case:
    scene: str
    obj: str
    offset_mm: tuple[int, int]
    hidden: bool = False

    def fields(self):
        return dict(asdict(self), offset_mm=list(self.offset_mm))


def panel(stage):
    if stage not in ("development", "office", "transfer"):
        raise ValueError(stage)
    scenes = TRANSFER if stage == "transfer" else ("office",)
    offsets = DEVELOPMENT if stage == "development" else QUALIFICATION
    return [Case(s, o, xy) for s, xy, o in product(scenes, offsets, OBJECTS)] + [
        Case(s, o, (0, 0), True) for s, o in product(scenes, OBJECTS)
    ]


def score(stage, rows):
    """Only complete, unique panels with all controls passing can open a gate."""
    expected = panel(stage)
    if len(rows) != len(expected) or any(
        any(row.get(k) != v for k, v in case.fields().items())
        for case, row in zip(expected, rows, strict=True)
    ):
        raise ValueError("Incomplete or mismatched lift panel")
    visible = [r for r in rows if not r["hidden"]]
    controls = [r for r in rows if r["hidden"]]
    errors = sum(r["status"] != "completed" for r in rows)
    successes = sum(r["status"] == "completed" and r["passed"] and r["final_contact_lift_s"] >= 1.
                    and r["max_lift_m"] >= .05 and r["failure"] is None for r in visible)
    stops = sum(r["status"] == "completed" and r["passed"] and r["simulated_seconds"] == 0
                and r["failure"] in ("pregrasp:missing_object", "pregrasp:unobserved_support")
                for r in controls)
    passed = (stage in THRESHOLD and errors == 0 and stops == len(controls)
              and 100 * successes >= THRESHOLD[stage] * len(visible))
    return dict(stage=stage, successes=successes, scheduled=len(visible), errors=errors,
                negative_stops=stops, controls=len(controls), gate_passed=passed,
                next_stage={"office": "transfer", "transfer": "expanded_tasks"}.get(stage) if passed else None)


def select_revision(reports):
    """Prefer the first equally successful candidate. Never rank missing trials."""
    if not reports or any(r["stage"] != "development" or r["errors"] for r in reports.values()):
        raise ValueError("Complete every matched development trial before selection")
    eligible = [v for v, r in reports.items() if r["controls"] == r["negative_stops"]]
    if not eligible:
        return None
    return max(eligible, key=lambda v: reports[v]["successes"])
