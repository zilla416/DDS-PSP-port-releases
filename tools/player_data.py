#!/usr/bin/env python3
"""Everything the PSP needs, made from your own disc image of Digital Devil Saga (USA), in one command.

  python tools/player_data.py --iso "D:\\Games\\Digital Devil Saga (USA).iso"

It writes a folder dds1_psp next to the image. Copy the folder PSP in it to the root of your memory card.

A new build, with the game on your memory card already (H: is the card here):

  python tools/player_data.py --iso "D:\\Games\\Digital Devil Saga (USA).iso" --update H:\\

It writes the new program onto the card. Your saves stay, and you do not need the folder dds1_psp for it. Does a new build need other rooms, music or films? Then it says so and changes nothing.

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
import re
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
SETTINGS = ("play.cfg", "runs.txt", "splash.pack")   # what lies beside the program and is made on our PC: the settings, and the eye splash
EXECUTABLE, TABLE, FILES = "SLUS_209.74;1", "DDS3.DDT;1", "DDS3.IMG;1"
ADD = ("MOVIE/E607*",)       # besides what psp_disc.py takes along by itself: as in the image the PSP was tested with
ROOM = 8 * 10**9             # bytes: 3.7 GB for the card (measured, 2026-12-25), and the work folder beside it
SECTOR = 2048
NOTES = "made.json"         # which tools made the data: beside the folder PSP, and since psp24 also with the game on the card
STEPS = (                    # what is made, the files it gives, and the tools whose change makes it new
	("1 of 4: the small disc image", ("dds1.iso",), ("psp_disc.py",)),
	("2 of 4: rooms, people and spells (the longest step)", ("rooms.shelf", "people4.shelf"), (*(Path(p).name for p in pack_all.MADE_BY), "pack_all.py", "pack_shelf.py")),
	("3 of 4: music", ("tunes.pack",), ("at3_pcm.py", "tune_pack.py")),
	("4 of 4: films", ("films",), ("film_pack.py", "movie_convert.py")))
OLD = {                      # checks() with the tools of psp21, psp22 and psp23, which left no note on the card. All three were the same (measured on their zips, 2026-12-26)
	STEPS[0][0]: "0e37a0ec0ba14e4182bd897d33a6c57df4bb8a28",
	STEPS[1][0]: "43335037205f2990762e9163d4f05317df4fa19e",
	STEPS[2][0]: "03343542e9c2a5a5f22be91b06c40ff8b3e5087b",
	STEPS[3][0]: "3c86cd10af2088f0d0bf1ddcd3423ddf384dbe8c"}
# A number of checks() now: the older ones whose tools make the very same files. Without a line here a changed comment sends every tester through a new conversion of half an hour.
SAME: Dict[str, Tuple[str, ...]] = {
	"757fc505d8a1c04ad30584b3227aae690c8280af": (OLD[STEPS[1][0]],)}   # spell_pack.py got other comments after psp25, the code is the same (compared without comments, 2026-12-27)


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


def checks() -> Dict[str, str]:
	"""For each step: a number that changes when a tool it uses changes."""
	return {title: digest(*(TOOLS / t for t in tools), ADD if "dds1.iso" in names else "") for title, names, tools in STEPS}


def still_good(note: Optional[str], now: str) -> bool:
	return note == now or note in SAME.get(now, ())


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

	want = checks()

	def step(k: int, make: Callable[[], None]) -> None:
		title, names, _ = STEPS[k]
		if still_good(notes.get(title), want[title]) and all((game / n).exists() for n in names):
			print(f"{title}: already there")
			return
		print(f"{title} ...", flush=True)
		start = time.monotonic()
		make()
		notes[title] = want[title]
		(out / NOTES).write_text(json.dumps(notes, indent=1), encoding="utf-8")
		print(f"  done, {(time.monotonic() - start) / 60:.0f} min")

	def shelves() -> None:
		take_files(disc, work)
		make_shelves(work, game, a.jobs)

	def tunes() -> None:
		take_files(disc, work)
		make_tunes(work, game, ffmpeg)
	step(0, lambda: psp_disc.make(a.iso, game / "dds1.iso", ADD) and None)
	step(1, shelves)
	step(2, tunes)
	if a.skip_films:
		print("4 of 4: films: left out, the game skips them")
	else:
		step(3, lambda: make_films(a.iso, work, game, ffmpeg, max(1, a.jobs // 3)))
	for name in SETTINGS:
		shutil.copyfile(ROOT / name, game / name)
	(game / NOTES).write_text(json.dumps(notes, indent=1), encoding="utf-8")   # goes along to the card: a later --update has to know what lies there
	(game / "EBOOT.PBP").write_bytes(program)
	shutil.rmtree(work, ignore_errors=True)
	return out


def card_name(given: str) -> str:
	"""On Windows "H:" means the folder one was in last on H:, and "H:\\" in quotes arrives as H:" there. Both mean the card."""
	given = given.rstrip('"')
	return given + "\\" if re.fullmatch("[A-Za-z]:", given) else given


def find_game(card: Path) -> Path:
	"""The game's folder on a memory card: also one folder deeper, as people sort their games (PSP/GAME/CAT_Apps), or named itself."""
	found = [card] if card.name == FOLDER else sorted({*card.glob(f"PSP/GAME/{FOLDER}"), *card.glob(f"PSP/GAME/*/{FOLDER}")})
	found = [p for p in found if p.is_dir()]
	if not found:
		raise DataError(f"no PSP/GAME/{FOLDER} on {card}. --update is for a memory card that has the game already: name its drive, like --update H:\\. For the first time, run this without --update")
	if len(found) > 1:
		raise DataError(f"the game is on {card} more than once. Name the folder itself: " + " or ".join(str(p) for p in found))
	return found[0]


def write_all(folder: Path, files: Sequence[Tuple[str, bytes]]) -> None:
	"""First everything beside the old files, read again, and only then the names change, in the order given. So a card that is pulled out too early has no half file."""
	try:
		for name, data in files:
			with (folder / f"{name}.new").open("wb") as f:
				f.write(data)
				f.flush()
				os.fsync(f.fileno())
			if (folder / f"{name}.new").read_bytes() != data:
				raise DataError(f"{folder / name}: the card does not keep what is written to it. Nothing was changed")
		for name, _ in files:
			os.replace(folder / f"{name}.new", folder / name)
	finally:
		for name, _ in files:
			try:
				(folder / f"{name}.new").unlink(missing_ok=True)
			except OSError:
				pass                                   # the card is gone: the reason is on its way already


def update(a: argparse.Namespace) -> None:
	game = find_game(Path(card_name(a.update)))
	program = program_part.fill(PART.read_bytes(), Disc(a.iso).read(EXECUTABLE))
	try:
		notes = {**OLD, **json.loads((game / NOTES).read_text(encoding="utf-8"))}
	except FileNotFoundError:
		notes = OLD
	except (ValueError, TypeError):
		notes = {}                                   # a damaged note proves nothing
	want = checks()
	films = STEPS[3][0]
	new = [title for title, names, _ in STEPS if (not still_good(notes.get(title), want[title]) or not all((game / n).exists() for n in names)) and not (title == films and not (game / "films").exists())]
	if new:
		raise DataError("the card needs more than the new program: " + "; ".join(t.partition(": ")[2] for t in new) + ". This build makes that in another way, or it is not on the card. Nothing was changed.\n"
			"Run the command without --update, then copy the folder PSP to the card. Your saves stay")
	files = [(name, (ROOT / name).read_bytes()) for name in SETTINGS] + [("EBOOT.PBP", program)]   # the program last: until then the old one starts
	had = {name: (game / name).read_bytes() if (game / name).exists() else None for name, _ in files}
	files = [(name, data) for name, data in files if had[name] != data]
	old = had.get("play.cfg")
	mine = old is not None and old.split() != (ROOT / "play.cfg").read_bytes().split()
	if mine:
		files.insert(0, ("play_old.cfg", old))
	write_all(game, files)
	print(f"{game} has the new build now. Your saves are as they were." if files else f"{game} has this build already.")
	if mine:
		print("The settings are new too. Yours are in play_old.cfg: did you change something there? Change it in play.cfg again.")
	print("Eject the card on the PC before you pull the cable.")


def main(argv: Optional[Sequence[str]] = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--iso", type=Path, required=True, help="your disc image of Digital Devil Saga (USA), a plain .iso")
	where = ap.add_mutually_exclusive_group()
	where.add_argument("--out", type=Path, help="the output folder (default: dds1_psp next to the image)")
	where.add_argument("--update", metavar="CARD", help="a memory card that has the game already, like H:\\ : only writes the new program onto it")
	ap.add_argument("--ffmpeg", help="the ffmpeg program (default: the one on the PATH)")
	ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="how many files at the same time (default: half of your processor)")
	ap.add_argument("--skip-films", action="store_true", help="no films: the game skips them")
	a = ap.parse_args(argv)
	try:
		if a.update is not None:
			update(a)
			return 0
		out = make_all(a)
	except (DataError, program_part.PartError, pack_all.RoomError, OSError, ValueError) as e:
		print(f"\nplayer_data: {e}", file=sys.stderr)
		return 1
	size = sum(p.stat().st_size for p in (out / "PSP").rglob("*") if p.is_file())
	print(f"\nReady: {size / 1e9:.1f} GB. Copy the folder PSP from {out} to the root of your memory card.")
	return 0


if __name__ == "__main__":
	sys.exit(main())
