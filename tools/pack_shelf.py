"""All packs of a folder in one big file, so that the PSP finds a pack without searching the card (platform/psp/shelf.h says why and how it looks inside).

    python tools/pack_shelf.py <folder> <ending, .room or .body> <out.shelf>

The packs hold converted game data: the output belongs outside the repo, never in git.
"""
import argparse
import struct
import sys
from pathlib import Path

MAGIC, HEAD, ENTRY, NAME, PIECE, MOST = b"DDSH", 16, 32, 24, 2048, 4096   # as platform/psp/shelf.h


def lay_out(packs):
	"""[(name, size)] -> [(name, place, size)] in the list's order, and the size of the whole file."""
	if not packs:
		raise ValueError("no packs")
	if len(packs) > MOST:
		raise ValueError(f"{len(packs)} packs, at most {MOST} fit")
	rows, last = [], None
	at = -(-(HEAD + ENTRY * len(packs)) // PIECE) * PIECE
	for name, size in sorted(packs, key=lambda p: p[0].lower()):
		if not 0 < len(name.encode()) < NAME:
			raise ValueError(f"{name!r}: a name has 1 to {NAME - 1} letters")
		if name.lower() == last:
			raise ValueError(f"{name!r} is there twice, capitals do not count")
		if size <= 0:
			raise ValueError(f"{name!r} is empty")
		last = name.lower()
		rows.append((name, at, size))
		at += -(-size // PIECE) * PIECE
	if at >= 1 << 32:
		raise ValueError("more than 4 GB")
	return rows, at


def write(folder, ending, out):
	if not ending.startswith("."):
		raise ValueError(f"the ending {ending!r} has no dot: the names of the packs would keep it")
	files = {p.name[:-len(ending)]: p for p in Path(folder).iterdir() if p.name.lower().endswith(ending)}
	rows, total = lay_out([(n, p.stat().st_size) for n, p in files.items()])
	part = Path(str(out) + ".part")
	try:
		with open(part, "wb") as f:
			f.write(MAGIC + struct.pack("<3I", len(rows), rows[0][1], total))
			f.write(b"".join(struct.pack(f"<{NAME}s2I", n.encode(), at, size) for n, at, size in rows))
			for n, at, size in rows:
				f.write(bytes(at - f.tell()))
				data = files[n].read_bytes()
				if len(data) != size:
					raise ValueError(f"{files[n]} changed while it was read")
				f.write(data)
			f.write(bytes(total - f.tell()))
		part.replace(out)
	finally:
		part.unlink(missing_ok=True)
	return len(rows), total


def main():
	p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("folder", type=Path)
	p.add_argument("ending")
	p.add_argument("out", type=Path)
	a = p.parse_args()
	try:
		n, total = write(a.folder, a.ending.lower(), a.out)
	except (OSError, ValueError) as e:
		sys.exit(f"pack_shelf: {e}")
	print(f"{a.out}: {n} packs, {total} bytes")


if __name__ == "__main__":
	main()
