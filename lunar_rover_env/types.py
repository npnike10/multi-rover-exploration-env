"""Public array and event schemas. Rovers have IDs 0..N-1 and the lander ID N."""
from typing import NotRequired, TypedDict
import numpy as np
from numpy.typing import NDArray

PacketID = tuple[int, int]
Transfer = tuple[int, int, list[PacketID]]
Drop = tuple[int, str, PacketID]
BoolGrid = NDArray[np.bool_]
FloatArray = NDArray[np.float64]


class Observation(TypedDict):
    pose: FloatArray
    region: BoolGrid
    region_id: int
    lander: tuple[float, float]
    terrain: NDArray[np.int8]
    f: float
    remaining: int
    mask: BoolGrid
    features: FloatArray
    ttl: None


class Frame(TypedDict):
    """Detached diagnostic values for one instant, including cumulative team discovery."""

    time: float
    poses: FloatArray
    links: BoolGrid
    queues: tuple[int, ...]
    observed: BoolGrid
    occupied: BoolGrid
    delivered: int


class StepInfo(TypedDict):
    timestep: int
    links: BoolGrid
    recipients: list[int]
    before: tuple[int, ...]
    after: tuple[int, ...]
    transfers: list[Transfer]
    drops: list[Drop]
    deliveries: list[PacketID]
    increment: int
    delivered: int
    coverage: float
    shortfall: float
    substeps: NotRequired[list[Frame]]
