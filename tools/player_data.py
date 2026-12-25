#!/usr/bin/env python3
"""Everything the PSP needs, made from your own disc image of Digital Devil Saga (USA), in one command.

  python tools/player_data.py --iso "D:\\Games\\Digital Devil Saga (USA).iso"

It writes a folder dds1_psp next to the image. Copy the folder PSP in it to the root of your memory card. Run it again after an update: only what changed is made again.

What it makes, in PSP/GAME/DDS1PORT:
  rooms.shelf, people4.shelf  the rooms, people and spells in a form the PSP's graphics chip reads (pack_all.py, pack_shelf.py)
  tunes.pack                  the streamed music for the PSP's sound chip (at3_pcm.py, tune_pack.py)
  films/                      the films for the PSP's own video part (film_pack.py)
  dds1.iso                    your image without what the PSP does not use: a memory card takes no file of 4 GB (psp_disc.py)
  EBOOT.PBP                   the program: program.part and the tables of the game's own executable, from your image (program_part.py)
Needs Python 3.9 or newer, numpy (pip install numpy), ffmpeg (a full build), and about 8 GB of free space while it works.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
for _folder in (str(ROOT), str(TOOLS)):
	if _folder not in sys.path:
		sys.path.insert(0, _folder)
from tools import pack_all, pack_shelf, program_part, psp_disc  # noqa: E402   (pack_all before numpy: it says how many threads numpy takes)

FOLDER = "DDS1PORT"
PART = ROOT / "program.part"
SETTINGS = ("play.cfg", "runs.txt")
EXECUTABLE, TABLE, FILES = "SLUS_209.74;1", "DDS3.DDT;1", "DDS3.IMG;1"
ADD = ("MOVIE/E607*",)       # besides what psp_disc.py takes along by itself: as in the image the PSP was tested with
ROOM = 8 * 10**9             # bytes: 3.7 GB for the card (measured, 2026-12-25), and the work folder beside it
SECTOR = 2048
NOTES = "made.json"


class DataError(Exception):
	pass


def disk_free(path: Path) -> int:
	return shutil.disk_usage(path).free


def find_ffmpeg(named: Optional[str]) -> Optional[str]:
	import movie_convert
	return movie_convert.find_ffmpeg(named)


def archive_files(ddt: bytes) -> Iterator[Tuple[str, int, int]]:
	"""Every file of the game's archive: its path, its first sector in DDS3.IMG, its size. The table (as the decomp's reader has it, decomp/tools/extract.py; the code is ours): rows of a name's place, a place and a count;
	the count is a file's size, or below 0 the number of rows of a folder, which begin at that place. The first row is the root."""
	seen = set()

	def walk(at: int, before: str) -> Iterator[Tuple[str, int, int]]:
		if at in seen or at + 12 > len(ddt):
			raise DataError("the game's file list (DDS3.DDT) is damaged")
		seen.add(at)
		text, place, count = struct.unpack_from("<IIi", ddt, at)
		end = ddt.find(b"\0", text)
		if end < 0 or not ddt[text:end].isascii():
			raise DataError("the game's file list (DDS3.DDT) is damaged")
		path = "/".join(filter(None, (before, ddt[text:end].decode("ascii"))))
		if count >= 0:
			yield path, place, count
			return
		for k in range(-count):
			yield from walk(place + 12 * k, path)
	try:
		yield from walk(0, "")
	except RecursionError as e:
		raise DataError("the game's file list (DDS3.DDT) is damaged") from e


class Disc:
	"""The player's image, only read."""
	def __init__(self, path: Path):
		self.path = path
		try:
			self.files = psp_disc.list_files(path)
		except (OSError, ValueError, struct.error, IndexError) as e:
			raise DataError(f"{path.name} is no disc image I can read. It has to be a plain .iso (not .chd, .cso, .bin): {e}") from e
		for name in (EXECUTABLE, TABLE, FILES):
			if name not in self.files:
				raise DataError(f"{path.name}: no {name[:-2]} on it. This needs Digital Devil Saga (USA), SLUS-20974, as a plain .iso")

	def read(self, name: str, at: int = 0, size: Optional[int] = None) -> bytes:
		lsn, whole = self.files[name]
		size = whole if size is None else size
		with self.path.open("rb") as f:
			f.seek(lsn * SECTOR + at)
			data = f.read(size)
		if at + size > whole or len(data) != size:
			raise DataError(f"{self.path.name} ends too early: is it whole?")
		return data


def digest(*parts: object) -> str:
	h = hashlib.sha1()
	for p in parts:
		h.update(p.read_bytes() if isinstance(p, Path) else str(p).encode())
	return h.hexdigest()


# ---- the steps ----
def take_files(disc: Disc, work: Path) -> int:
	"""The files the packs are made from, out of the game's archive."""
	count = 0
	for path, sector, size in archive_files(disc.read(TABLE)):
		if not (pack_all.kind_of(path.rpartition("/")[2]) or path.lower().endswith(".at3")):
			continue
		out = work / "disc" / path
		if work.resolve() not in out.resolve().parents:
			raise DataError(f"a file that wants to lie elsewhere: {path}")
		if not out.is_file() or out.stat().st_size != size:
			out.parent.mkdir(parents=True, exist_ok=True)
			out.write_bytes(disc.read(FILES, sector * SECTOR, size))
		count += 1
	return count


def make_shelves(work: Path, game: Path, jobs: int) -> None:
	results = pack_all.run(work / "disc", work / "packs", jobs=jobs, tell=lambda done, of: print(f"\r  {done} of {of}", end="", flush=True))
	print(f"\r  {sum(bool(r.packs) for r in results.values())} of {len(results)} files have something for the PSP")
	for ending, name in ((".room", "rooms.shelf"), (".body", "people4.shelf")):
		pack_shelf.write(work / "packs", ending, game / name)


def make_tunes(work: Path, game: Path, ffmpeg: str) -> None:
	import at3_pcm
	import tune_pack
	music = next((p for p in sorted((work / "disc").iterdir()) if p.name.lower() == "soundat3"), None)
	if not music:
		raise DataError("no music on the disc")
	at3_pcm.convert(music, work / "pcm", at3_pcm.ffmpeg_decoder(ffmpeg))
	print(f"  {tune_pack.write(music, work / 'pcm', game / 'tunes.pack')} tracks")


def make_films(iso: Path, work: Path, game: Path, ffmpeg: str, jobs: int) -> None:
	import film_pack
	film_pack.FFMPEG = ffmpeg
	if film_pack.main(["--iso", str(iso), "--out", str(game / "films"), "--jobs", str(jobs)]):
		raise DataError("not all films could be made: see the lines above. Run it again, or leave them out with --skip-films")
	shutil.rmtree(game / "films" / "work", ignore_errors=True)


def make_all(a: argparse.Namespace) -> Path:
	out = (a.out or a.iso.resolve().parent / "dds1_psp").resolve()
	if ROOT == out or ROOT in out.parents:
		raise DataError(f"{out} is inside this folder of tools: name another place with --out")
	ffmpeg = find_ffmpeg(a.ffmpeg)
	if not ffmpeg:
		raise DataError("ffmpeg not found. On Windows: winget install Gyan.FFmpeg, then open a new command window. Or name it with --ffmpeg")
	game, work = out / "PSP" / "GAME" / FOLDER, out / "work"
	free = disk_free(next(p for p in (out, *out.parents) if p.exists()))
	if free < ROOM and not (game / "EBOOT.PBP").exists():
		raise DataError(f"{free / 1e9:.1f} GB free for {out}: {ROOM / 1e9:.0f} GB are needed while it works")
	disc = Disc(a.iso)
	program = program_part.fill(PART.read_bytes(), disc.read(EXECUTABLE))   # before anything is made: it knows the right disc
	for folder in (game / "saves", game / "files", work):
		folder.mkdir(parents=True, exist_ok=True)
	(game / "EBOOT.PBP").unlink(missing_ok=True)                            # the program comes last: a folder that is not whole does not start
	try:
		notes: Dict[str, str] = json.loads((out / NOTES).read_text(encoding="utf-8"))
	except (OSError, ValueError):
		notes = {}

	def step(title: str, names: Sequence[str], tools: Sequence[str], make: Callable[[], None], also: object = "") -> None:
		check = digest(*(TOOLS / t for t in tools), also)
		if notes.get(title) == check and all((game / n).exists() for n in names):
			print(f"{title}: already there")
			return
		print(f"{title} ...", flush=True)
		start = time.monotonic()
		make()
		notes[title] = check
		(out / NOTES).write_text(json.dumps(notes, indent=1), encoding="utf-8")
		print(f"  done, {(time.monotonic() - start) / 60:.0f} min")

	def shelves() -> None:
		take_files(disc, work)
		make_shelves(work, game, a.jobs)

	def tunes() -> None:
		take_files(disc, work)
		make_tunes(work, game, ffmpeg)
	step("1 of 4: the small disc image", ["dds1.iso"], ["psp_disc.py"], lambda: psp_disc.make(a.iso, game / "dds1.iso", ADD) and None, ADD)
	step("2 of 4: rooms, people and spells (the longest step)", ["rooms.shelf", "people4.shelf"], [Path(p).name for p in pack_all.MADE_BY] + ["pack_all.py", "pack_shelf.py"], shelves)
	step("3 of 4: music", ["tunes.pack"], ["at3_pcm.py", "tune_pack.py"], tunes)
	if a.skip_films:
		print("4 of 4: films: left out, the game skips them")
	else:
		step("4 of 4: films", ["films"], ["film_pack.py", "movie_convert.py"], lambda: make_films(a.iso, work, game, ffmpeg, max(1, a.jobs // 3)))
	for name in SETTINGS:
		shutil.copyfile(ROOT / name, game / name)
	(game / "EBOOT.PBP").write_bytes(program)
	shutil.rmtree(work, ignore_errors=True)
	return out


def main(argv: Optional[Sequence[str]] = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--iso", type=Path, required=True, help="your disc image of Digital Devil Saga (USA), a plain .iso")
	ap.add_argument("--out", type=Path, help="the output folder (default: dds1_psp next to the image)")
	ap.add_argument("--ffmpeg", help="the ffmpeg program (default: the one on the PATH)")
	ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="how many files at the same time (default: half of your processor)")
	ap.add_argument("--skip-films", action="store_true", help="no films: the game skips them")
	a = ap.parse_args(argv)
	try:
		out = make_all(a)
	except (DataError, program_part.PartError, pack_all.RoomError, OSError, ValueError) as e:
		print(f"\nplayer_data: {e}", file=sys.stderr)
		return 1
	size = sum(p.stat().st_size for p in (out / "PSP").rglob("*") if p.is_file())
	print(f"\nReady: {size / 1e9:.1f} GB. Copy the folder PSP from {out} to the root of your memory card.")
	return 0


if __name__ == "__main__":
	sys.exit(main())
