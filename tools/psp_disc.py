#!/usr/bin/env python3
"""A small disc image for the PSP, made from the owner's own disc image: only the files the game reads in this test.

	python3 tools/psp_disc.py <the owner's image.iso> <output.iso, outside this repo> [--add 'MOVIE/E607*' ...]

Why: the full image is 4.5 GB. A PSP memory card is FAT32, which holds no file of 4 GB or more. DDS3.DDT (the file list) and DDS3.IMG
(all files) are 1.5 GB. The start opens two films (the logo and the title) and does not go on without them; a lost battle opens a
third. No film is shown: the files only have to be there. A story scene waits for its voice file (MOVIE/E<scene>_...), so --add brings those along. The rest is movies and PS2 driver modules, which this test does not use. The game finds all of them by name, so their place on the disc may change. The input is only read. The output is game data: never commit it, never share it.
"""
from __future__ import annotations

import argparse
import struct
import sys
from fnmatch import fnmatch
from pathlib import Path
from typing import BinaryIO, Dict, Iterator, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
SECTOR = 2048
KEEP = ("DDS3.DDT;1", "DDS3.IMG;1", "MOVIE2/TITLE.IPS;1", "MOVIE2/LOG_ANI.IPU;1", "MOVIE2/G_OVER.IPS;1")
DESCRIPTOR_SECTOR, FOLDER_SECTOR = 16, 18


def both(value: int, code: str) -> bytes:
	"""ISO 9660 stores a number twice, in both byte orders."""
	return struct.pack("<" + code, value) + struct.pack(">" + code, value)


def record(name: bytes, lsn: int, size: int, flags: int = 0) -> bytes:
	length = 33 + len(name) + (len(name) + 1) % 2
	return bytes([length, 0]) + both(lsn, "I") + both(size, "I") + bytes(7) + bytes([flags, 0, 0]) + both(1, "H") + bytes([len(name)]) + name + bytes((len(name) + 1) % 2)


def descriptor(sectors: int, folder_lsn: int, folder_size: int) -> bytes:
	out = bytearray(SECTOR)
	out[0:7] = b"\x01CD001\x01"
	out[8:72] = b" " * 64
	out[80:88] = both(sectors, "I")
	out[120:128] = both(1, "H") + both(1, "H")
	out[128:132] = both(SECTOR, "H")
	out[156:190] = record(b"\0", folder_lsn, folder_size, 2)
	return bytes(out)


def folder_records(f: BinaryIO, lsn: int, size: int) -> Iterator[Tuple[str, bool, int, int]]:
	"""(name, is a folder, first sector, bytes) of everything in one folder but itself and its parent."""
	f.seek(lsn * SECTOR)
	folder, at = f.read(size), 0
	while at < len(folder):
		length = folder[at]
		if length == 0:   # records never cross a sector: the rest of this one is empty
			at = (at // SECTOR + 1) * SECTOR
			continue
		name = folder[at + 33:at + 33 + folder[at + 32]].decode("latin-1")
		if name not in ("\0", "\1"):
			yield name, bool(folder[at + 25] & 2), struct.unpack_from("<I", folder, at + 2)[0], struct.unpack_from("<I", folder, at + 10)[0]
		at += length


def list_files(image: Path) -> Dict[str, Tuple[int, int]]:
	"""{name: (first sector, bytes)} of the files in the image's top folder and in the folders there ("FOLDER/NAME")."""
	out = {}
	with image.open("rb") as f:
		f.seek(DESCRIPTOR_SECTOR * SECTOR)
		pvd = f.read(SECTOR)
		if pvd[:6] != b"\x01CD001":
			raise ValueError(f"{image} is not a disc image")
		for name, is_folder, lsn, size in folder_records(f, struct.unpack_from("<I", pvd, 158)[0], struct.unpack_from("<I", pvd, 166)[0]):
			if is_folder:
				out.update({f"{name}/{n}": (l, s) for n, sub, l, s in folder_records(f, lsn, size) if not sub})
			else:
				out[name] = lsn, size
	return out


def make(source: Path, target: Path, add: Sequence[str] = ()) -> int:
	"""Returns the size of the new image in bytes. add: patterns of more files to keep."""
	if ROOT == target.resolve() or ROOT in target.resolve().parents:
		raise ValueError(f"{target} is inside the repo: game files are never written there")
	found = list_files(source)
	keep = list(KEEP)
	for pattern in add:
		more = [n for n in sorted(found) if fnmatch(n, pattern) and n not in keep]
		if not more:
			raise ValueError(f"{source} has nothing (more) like {pattern}")
		keep += more
	for name in keep:
		if name not in found:
			raise ValueError(f"{source} has no {name}")
		if found[name][0] * SECTOR + found[name][1] > source.stat().st_size:
			raise ValueError(f"{source} ends inside {name}")
	# the top folder, then the folders in it, then the files
	inside: Dict[str, list] = {"": []}
	for name in keep:
		inside.setdefault(name.rpartition("/")[0], []).append(name)
	folder_bytes = {d: 68 + sum(33 + 1 + len(n.rpartition("/")[2]) for n in names) + (sum(34 + len(o) for o in inside if o) if not d else 0) for d, names in inside.items()}
	folder_at, at = {}, FOLDER_SECTOR
	for d, size in folder_bytes.items():
		folder_at[d] = at
		folder_bytes[d] = (size // (SECTOR - 64) + 1) * SECTOR   # room for the gap at a sector's end: a record never crosses it
		at += folder_bytes[d] // SECTOR
	place = {}
	for name in keep:
		place[name] = at
		at += (found[name][1] + SECTOR - 1) // SECTOR
	folders = {}
	for d, names in inside.items():
		records = [record(b"\0", folder_at[d], folder_bytes[d], 2), record(b"\1", folder_at[""], folder_bytes[""], 2)]
		if not d:
			records += [record(o.encode(), folder_at[o], folder_bytes[o], 2) for o in inside if o]
		records += [record(n.rpartition("/")[2].encode(), place[n], found[n][1]) for n in names]
		data = b""
		for r in records:
			if len(data) % SECTOR + len(r) > SECTOR:
				data += bytes(-len(data) % SECTOR)
			data += r
		if len(data) > folder_bytes[d]:
			raise ValueError(f"the list of folder {d or '(top)'} does not fit")
		folders[d] = data
	target.parent.mkdir(parents=True, exist_ok=True)
	part = target.with_name(target.name + ".part")
	with source.open("rb") as src, part.open("wb") as dst:
		dst.truncate(at * SECTOR)
		dst.seek(DESCRIPTOR_SECTOR * SECTOR)
		dst.write(descriptor(at, folder_at[""], folder_bytes[""]))
		for d, data in folders.items():
			dst.seek(folder_at[d] * SECTOR)
			dst.write(data)
		for name in keep:
			src.seek(found[name][0] * SECTOR)
			dst.seek(place[name] * SECTOR)
			left = found[name][1]
			while left:
				piece = src.read(min(left, 4 << 20))
				if not piece:
					raise ValueError(f"{source} ends inside {name}")
				dst.write(piece)
				left -= len(piece)
	part.replace(target)
	return at * SECTOR


def main() -> int:
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("source", type=Path)
	ap.add_argument("target", type=Path)
	ap.add_argument("--add", nargs="+", default=[], metavar="PATTERN", help="more files of the image, like MOVIE/E607*")
	args = ap.parse_args()
	try:
		print(f"{args.target}: {make(args.source, args.target, args.add)} bytes")
	except (OSError, ValueError) as e:
		print(f"psp_disc: {e}", file=sys.stderr)
		return 1
	return 0


if __name__ == "__main__":
	sys.exit(main())
