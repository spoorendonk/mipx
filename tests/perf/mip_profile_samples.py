"""Reads profile_sampler.c's samples and gives each one its stack of source frames (#888)."""

from __future__ import annotations

import array
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

IMAGE_SPAN = 1 << 28  # an address this far past an image's start is another image's
TEXT = 0x100000000  # where atos is told an image starts, so that its answers can be kept


@dataclass(frozen=True)
class Frame:
    name: str  # with its arguments; a system library's own name for its code
    file: str = ""
    line: int = 0


@dataclass
class Sample:
    stack: list[int]  # return addresses, innermost first
    instructions: int
    cycles: int


@dataclass
class Profile:
    samples: list[Sample]
    images: list[tuple[int, str]]  # (start, path), by start


def read_images(path: Path) -> list[tuple[int, str]]:
    images = []
    for line in path.read_text().splitlines():
        start, _, image = line.partition(" ")
        images.append((int(start, 16), image))
    return sorted(images)


def read_profile(prefix: Path) -> Profile:
    words = array.array("Q")
    words.frombytes(prefix.with_suffix(".samples").read_bytes())
    samples = []
    at = 0
    while at < len(words):
        depth, instructions, cycles, link = words[at : at + 4]
        stack = words[at + 4 : at + 4 + depth].tolist()
        # A leaf function that keeps no frame of its own: its caller is only in
        # the link register. (One that has a frame leaves an address of its own
        # there, or the one the frame holds.)
        samples.append(Sample([stack[0], -link, *stack[1:]], instructions, cycles))
        at += 4 + depth
    return Profile(samples, read_images(prefix.with_suffix(".images")))


_ATOS = re.compile(r"^(?P<name>.*) \(in [^()]*\)(?: \((?P<file>[^():]+):(?P<line>\d+)\)| \+ \d+)?$")


def parse_atos(text: str) -> list[list[Frame]]:
    """atos -i's answers: the frames of an address, innermost first, then an empty line."""
    answers = []
    for block in text.strip("\n").split("\n\n"):
        frames = []
        for line in block.splitlines():
            match = _ATOS.match(line)
            if match is None:
                frames.append(Frame(line.strip()))
            else:
                frames.append(Frame(match["name"], match["file"] or "", int(match["line"] or 0)))
        answers.append(frames)
    return answers


@dataclass
class Symbols:
    """Frames by image and offset, asked of atos once for each address."""

    sources: tuple[str, ...]  # the images with debug information, by a part of their file name
    known: dict[tuple[str, int], list[Frame]] = field(default_factory=dict)

    def has_source(self, path: str) -> bool:
        return any(source in Path(path).name for source in self.sources)

    def load(self, wanted: Iterable[tuple[str, int]]) -> None:
        by_image: dict[str, set[int]] = {}
        for path, offset in wanted:
            if (path, offset) not in self.known:
                by_image.setdefault(path, set()).add(offset)
        for path, offsets in by_image.items():
            if not self.has_source(path):
                for offset in offsets:
                    self.known[path, offset] = [Frame(Path(path).name)]
                continue
            order = sorted(offsets)
            with tempfile.NamedTemporaryFile("w", suffix=".addresses") as f:
                f.write("\n".join(hex(TEXT + offset) for offset in order) + "\n")
                f.flush()
                args = ["atos", "-o", path, "-arch", "arm64", "-l", hex(TEXT), "-i", "-f", f.name]
                done = subprocess.run(args, capture_output=True, text=True, check=True)
            answers = parse_atos(done.stdout)
            if len(answers) != len(order):
                raise SystemExit(f"atos gave {len(answers)} answers for {len(order)} addresses")
            for offset, frames in zip(order, answers, strict=True):
                self.known[path, offset] = frames


def function(frames: list[Frame]) -> str:
    """The function an address is in, without the ones inlined into it there."""
    return frames[-1].name


def stacks(profile: Profile, symbols: Symbols) -> list[list[Frame]]:
    """Each sample's frames, innermost first, inlined ones included."""

    def place(address: int) -> tuple[str, int] | None:
        for start, path in reversed(profile.images):
            if start <= address:
                return (path, address - start) if address - start < IMAGE_SPAN else None
        return None

    # A return address is the instruction after the call, maybe another line's.
    placed = [
        [place(sample.stack[0]), *(place(abs(a) - 1) for a in sample.stack[1:])]
        for sample in profile.samples
    ]
    symbols.load({at for places in placed for at in places if at is not None})
    result = []
    for places in placed:
        found = [symbols.known[at] if at is not None else [] for at in places]
        leaf, link, *callers = found
        if link and (
            not leaf
            or function(link) == function(leaf)
            or (callers and callers[0] and function(link) == function(callers[0]))
        ):
            link = []
        result.append([frame for frames in (leaf, link, *callers) for frame in frames])
    return result
