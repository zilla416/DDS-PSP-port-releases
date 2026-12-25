#!/usr/bin/env python3
"""The PSP program without the game's own data. The player's disc brings that back.

  python tools/program_part.py cut <EBOOT.PBP> <the game's executable> <out.part>       before a build is given away
  python tools/program_part.py fill <in.part> <the game's executable> <EBOOT.PBP>       on the player's PC (tools/player_data.py does it)

💡 Like a cookbook with the lines "now page 12 of the book you have at home": without that book it is no recipe.

The program holds tables and texts of the game's executable (SLUS_209.74), many with pointers in them that were changed for the PSP. Each piece of LEAST bytes or more that stands there too is cut out.
The part says where to find it and, for the changed bytes between, by how much they differ (the way of bsdiff, Colin Percival, 2003; the code is ours).

The file: "DDSPART1"; the SHA-1 of the executable and of the whole program; then, pressed (LZMA): the program's size and the number of steps (2 x 32 bit); the steps (3 x 32 bit: own bytes, bytes from the executable,
where they lie there); the differences, one for each byte from the executable; the own bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import lzma
import struct
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAGIC = b"DDSPART1"
LEAST = 12       # bytes. A port choice: three numbers in a row that are the same are no chance any more
LIVELY = 4       # so many different bytes a piece must have to count: zeros and the like belong to nobody
ENOUGH = 64      # the search along two pieces ends when it has lost this much against its best place
MOST_TWINS = 16  # places looked at when a piece is in the executable many times
Step = Tuple[int, int, int]


class PartError(ValueError):
	pass


def _windows(data: bytes) -> np.ndarray:
	"""A number for the LEAST bytes that begin at each place; equal pieces have equal numbers."""
	if len(data) < LEAST:
		return np.zeros(0, np.uint64)
	b = np.frombuffer(data, np.uint8).astype(np.uint64)
	out = np.zeros(len(data) - LEAST + 1, np.uint64)
	for k in range(LEAST):
		out = out * np.uint64(0x9E3779B97F4A7C15) + b[k:k + len(out)] + np.uint64(1)
	return out


def _lively(data: bytes) -> np.ndarray:
	"""For each place: do the LEAST bytes there count?"""
	rows = np.sort(np.lib.stride_tricks.sliding_window_view(np.frombuffer(data, np.uint8), LEAST), 1) if len(data) >= LEAST else np.zeros((0, LEAST), np.uint8)
	return (np.diff(rows, axis=1) != 0).sum(1) + 1 >= LIVELY


def _along(a: np.ndarray, b: np.ndarray) -> Tuple[int, int]:
	"""How far two pieces go together, from their beginning, and how good that is: one for each equal byte, one less for each other."""
	best, best_at, score, at, size = 0, 0, 0, 0, 256
	most = min(len(a), len(b))
	while at < most:
		row = np.where(a[at:min(at + size, most)] == b[at:min(at + size, most)], 1, -1).cumsum() + score
		top = int(row.argmax())
		if row[top] > best:
			best, best_at = int(row[top]), at + top + 1
		score = int(row[-1])
		if score < best - ENOUGH:
			break
		at, size = at + size, size * 2
	return best_at, best


def cut(program: bytes, game: bytes) -> bytes:
	mine, theirs = _windows(program), _windows(game)
	order = np.argsort(theirs, kind="stable")
	keys = theirs[order]
	first = np.searchsorted(keys, mine)
	found = np.flatnonzero((first < len(keys)) & (keys[np.minimum(first, len(keys) - 1)] == mine) & _lively(program)) if len(keys) else np.zeros(0, np.int64)
	a, b = np.frombuffer(program, np.uint8), np.frombuffer(game, np.uint8)
	steps: List[Step] = []
	changes, own, done, k = [], [], 0, 0
	while (k := int(np.searchsorted(found, done))) < len(found):
		p = int(found[k])
		best = None
		for q in order[first[p]:first[p] + MOST_TWINS]:
			q = int(q)
			if keys[np.searchsorted(keys, theirs[q])] != mine[p]:
				break
			on, good = _along(a[p:], b[q:])
			back, more = _along(a[done:p][::-1], b[:q][::-1])
			if best is None or good + more > best[0]:
				best = good + more, p - back, q - back, on + back
		if best is None or best[3] < LEAST:
			raise PartError(f"a piece at {p:#x} that cannot be cut out")
		_, at, there, size = best
		steps.append((at - done, size, there))
		own.append(program[done:at])
		changes.append((a[at:at + size] - b[there:there + size]).tobytes())
		done = at + size
	steps.append((len(program) - done, 0, 0))
	own.append(program[done:])
	return pack_part(steps, b"".join(changes), b"".join(own), program, game)


def pack_part(steps: Sequence[Step], changes: bytes, own: bytes, program: bytes, game: bytes) -> bytes:
	body = struct.pack("<2I", len(program), len(steps)) + b"".join(struct.pack("<3I", *s) for s in steps) + changes + own
	return MAGIC + hashlib.sha1(game).digest() + hashlib.sha1(program).digest() + lzma.compress(body, preset=9)


def _open(part: bytes) -> Tuple[bytes, bytes, int, List[Step], bytes, bytes]:
	if part[:8] != MAGIC or len(part) < 48:
		raise PartError("this is no part of a program")
	try:
		body = lzma.decompress(part[48:])
		size, count = struct.unpack_from("<2I", body)
		steps = [struct.unpack_from("<3I", body, 8 + 12 * k) for k in range(count)]
	except (lzma.LZMAError, EOFError, struct.error) as e:
		raise PartError("the part is damaged: download it again") from e
	at = 8 + 12 * count
	taken = sum(s[1] for s in steps)
	if len(body) != at + taken + sum(s[0] for s in steps):
		raise PartError("the part is damaged: download it again")
	return part[8:28], part[28:48], size, steps, body[at:at + taken], body[at + taken:]


def own_pieces(part: bytes) -> List[bytes]:
	"""What the part brings of its own."""
	*_, steps, _, own = _open(part)
	out, at = [], 0
	for mine, _, _ in steps:
		out.append(own[at:at + mine])
		at += mine
	return out


def left_over(part: bytes, game: bytes) -> int:
	"""How many pieces of LEAST bytes of the executable still stand in the part. It has to be 0."""
	rows = [_windows(piece)[_lively(piece)] for piece in own_pieces(part) if len(piece) >= LEAST]
	return int(np.isin(np.concatenate(rows), _windows(game)).sum()) if rows else 0


def fill(part: bytes, game: bytes) -> bytes:
	wants, gives, size, steps, changes, own = _open(part)
	if hashlib.sha1(game).digest() != wants:
		raise PartError("this is another disc: the build needs Digital Devil Saga (USA), SLUS_209.74")
	out, at_own, at_change = [], 0, 0
	there = np.frombuffer(game, np.uint8)
	for mine, taken, place in steps:
		out.append(own[at_own:at_own + mine])
		at_own += mine
		piece = there[place:place + taken]
		if len(piece) != taken:
			raise PartError("the part is damaged: download it again")
		out.append((piece + np.frombuffer(changes, np.uint8, taken, at_change)).tobytes() if taken else b"")
		at_change += taken
	program = b"".join(out)
	if len(program) != size or hashlib.sha1(program).digest() != gives:
		raise PartError("the part is damaged: download it again")
	return program


def main(argv: Optional[Sequence[str]] = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("what", choices=("cut", "fill"))
	ap.add_argument("source", type=Path)
	ap.add_argument("game", type=Path)
	ap.add_argument("out", type=Path)
	a = ap.parse_args(argv)
	try:
		if ROOT in a.out.resolve().parents:
			raise PartError(f"{a.out} is inside the repo: programs are never written there")
		game = a.game.read_bytes()
		if a.what == "fill":
			a.out.write_bytes(fill(a.source.read_bytes(), game))
			return 0
		program = a.source.read_bytes()
		part = cut(program, game)
		if fill(part, game) != program or left_over(part, game):
			raise PartError("the part is not right, nothing is written")
		a.out.write_bytes(part)
		steps = _open(part)[3]
		print(f"{a.out.name}: {len(part)} bytes; {sum(s[1] for s in steps)} of {len(program)} bytes come from the disc, in {len(steps) - 1} pieces")
	except (PartError, OSError) as e:
		print(f"program_part: {e}", file=sys.stderr)
		return 1
	return 0


if __name__ == "__main__":
	sys.exit(main())
