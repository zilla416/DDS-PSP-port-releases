#!/usr/bin/env python3
"""Turns all rooms and figures of a folder with the game's files into packs for the PSP, several at a time, and says which ones it could not do and why.

  python tools/pack_all.py <folder with fld/ and model/> <folder for packs, outside this repo> [--jobs 6] [--only 'f021*'] [--bones 4]

A room is fNNN_MMM.LB (MMM 000 holds scripts only: tools/room_pack.py), a figure is *.PB (tools/people_pack.py), a story scene *.PM1 (tools/scene_pack.py), a spell *.BED (tools/spell_pack.py; most have nothing in them that needs a pack). The program on the PSP finds a pack by the file's name alone, so two files of one name are an error.
A file that is as it was, made by the same tools, whose packs still have their sizes, is left alone: made.json in the packs' folder remembers. A failed file has no pack, also not an old one.
The answer to the shell: 0 all made, 1 some failed, 2 it could not begin. Packs hold game data: they never go into the repo.
"""
from __future__ import annotations

import argparse
import collections
import fnmatch
import functools
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
	sys.path.insert(0, str(ROOT))
for _library in ("OPENBLAS", "OMP", "MKL"):   # before numpy is loaded, and for the workers: the matrices here are tiny. On all threads a story scene took 583 seconds of the processor, on one 9
	os.environ.setdefault(_library + "_NUM_THREADS", "1")
from tools import people_pack, scene_pack, spell_pack  # noqa: E402

room_pack = people_pack.rp   # the copy the figure tool uses: its errors are of that one's type
RoomError = room_pack.RoomError

NOTES = "made.json"
SAVE_EACH = 25            # files between two savings of the notes, a port choice
TRIAL = ".twice-"      # folders for files that share their name
ROOM = re.compile(r"f\d{3}_(?!000)\d{3}\.lb", re.I)
MADE_BY = ("tools/room_pack.py", "tools/people_pack.py", "tools/scene_pack.py", "tools/spell_pack.py", "tools/game_files.py")
Made = List[Tuple[str, dict]]


class Result(NamedTuple):
	packs: Dict[str, int]      # name and bytes
	counts: dict
	error: str
	fresh: bool                # made or tried in this run


def make_room(source: Path, folder: Path) -> Made:
	name = source.stem + ".room"
	return [(name, room_pack.write_pack(folder / name, room_pack.read_room(source)))]


def make_figure(source: Path, folder: Path, bones: int = people_pack.USUAL_BONES) -> Made:
	return people_pack.make(source, folder, bones)


def make_scene(source: Path, folder: Path, bones: int = people_pack.USUAL_BONES) -> Made:
	return scene_pack.make(source, folder, bones)


def make_spell(source: Path, folder: Path, bones: int = people_pack.USUAL_BONES) -> Made:
	return spell_pack.make(source, folder, bones)


MAKERS: Dict[str, Callable[[Path, Path], Made]] = {"room": make_room, "figure": make_figure, "scene": make_scene, "spell": make_spell}


def kind_of(name: str) -> str:
	return "room" if ROOM.fullmatch(name) else "figure" if name.lower().endswith(".pb") else "scene" if name.lower().endswith((".pm1", ".be")) else "spell" if name.lower().endswith(".bed") or name.lower() == "syseff.lb" else ""


def be_polite() -> None:
	"""This PC is shared: below the others."""
	if os.name == "nt":
		import ctypes
		ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)   # BELOW_NORMAL_PRIORITY_CLASS, learn.microsoft.com "SetPriorityClass"
	else:
		os.nice(10)


def one(maker: Callable[[Path, Path], Made], source: Path, folder: Path) -> Tuple[Dict[str, int], dict, str]:
	"""Into a folder of its own first: only a whole pack gets to the others."""
	work = Path(tempfile.mkdtemp(prefix=".work-", dir=folder))
	try:
		made = maker(source, work)
		sizes = {name: (work / name).stat().st_size for name, _ in made}
		for name in sizes:
			os.replace(work / name, folder / name)
		return sizes, dict(collections.Counter({k: v for _, counts in made for k, v in counts.items()})), ""
	except (RoomError, people_pack.PeopleError, OSError) as e:
		return {}, {}, str(e).replace(str(source), source.name)
	except Exception as e:  # noqa: BLE001   a tool that breaks on one file must not stop the others; it is named and counted
		return {}, {}, f"BROKE: {type(e).__name__}: {e}"
	finally:
		shutil.rmtree(work, ignore_errors=True)


def made_by(paths: Sequence[str] = MADE_BY) -> str:
	return hashlib.sha1(b"".join((ROOT / p).read_bytes() for p in paths)).hexdigest()


def run(source: Path, folder: Path, makers: Dict[str, Callable[[Path, Path], Made]] = MAKERS, jobs: int = 6, only: str = "*", tool: Optional[str] = None, tell: Callable[[int, int], None] = lambda done, of: None) -> Dict[str, Result]:
	"""tell: is told after each file how many are done, of how many."""
	source, folder, tool = Path(source).resolve(), Path(folder).resolve(), tool or made_by()
	if folder == ROOT or ROOT in folder.parents:
		raise RoomError(f"{folder} is inside the repo: game data is never written there")
	if not source.is_dir():
		raise RoomError(f"{source} is no folder")
	folder.mkdir(parents=True, exist_ok=True)
	for old in folder.glob(TRIAL + "*"):   # of a run that was stopped
		shutil.rmtree(old, ignore_errors=True)
	try:
		notes = json.loads((folder / NOTES).read_text(encoding="utf-8"))
	except (OSError, ValueError):
		notes = {}
	files = {p.relative_to(source).as_posix(): kind_of(p.name) for p in sorted(source.rglob("*")) if kind_of(p.name)}
	names = collections.defaultdict(list)
	for path, kind in files.items():
		names[(kind, Path(path).stem.lower())].append(path)
	results: Dict[str, Result] = {}
	todo, doubles = [], {}
	told = [0]
	for number, (path, kind) in enumerate(files.items()):
		if not fnmatch.fnmatch(Path(path).name.lower(), only.lower()):
			continue
		same = names[(kind, Path(path).stem.lower())]
		if len(same) > 1 and len({(source / p).read_bytes() for p in same}) == 1:   # then it does not matter which
			if path != same[0]:
				results[path] = Result({}, {}, f"the same file as {same[0]}", True)
				continue
			same = [path]
		check = " ".join([tool] + [hashlib.sha1((source / p).read_bytes()).hexdigest() for p in [path] + [p for p in same if p != path]])
		note = notes.get(path, {})
		here = {n: (folder / n).stat().st_size if (folder / n).is_file() else -1 for n in note.get("packs", {})}
		if note.get("check") == check and here and here == note["packs"]:
			results[path] = Result(note["packs"], note["counts"], "", False)
			continue
		for n in here:
			(folder / n).unlink(missing_ok=True)
		notes.pop(path, None)
		place = folder
		if len(same) > 1:
			place = doubles[path] = folder / f"{TRIAL}{number}"   # both would write the same names: each in a folder of its own, then the only good one goes to the others
			place.mkdir()
		todo.append((path, kind, check, place))

	def done(path: str, check: str, got: Tuple[Dict[str, int], dict, str]) -> None:
		results[path] = Result(*got, True)
		if got[0] and path not in doubles:
			notes[path] = {"check": check, "packs": got[0], "counts": got[1]}
		told[0] += 1
		if told[0] % SAVE_EACH == 0:   # a run that is stopped goes on from here
			keep_notes()
		tell(told[0], len(todo))

	def judge_doubles(checks: Dict[str, str]) -> None:
		for path, place in doubles.items():
			good = [p for p in names[(files[path], Path(path).stem.lower())] if p in results and results[p].packs]
			if good == [path]:
				for n in results[path].packs:
					os.replace(place / n, folder / n)
				notes[path] = {"check": checks[path], "packs": results[path].packs, "counts": results[path].counts}
		for path in [p for p in doubles if results[p].packs and p not in notes]:   # two good ones: nobody knows which the game means
			results[path] = Result({}, {}, "this name is there twice: " + ", ".join(names[(files[path], Path(path).stem.lower())]), True)
		for place in doubles.values():
			shutil.rmtree(place, ignore_errors=True)

	def keep_notes() -> None:
		part = folder / (NOTES + ".part")
		part.write_text(json.dumps(notes, indent=0, sort_keys=True), encoding="utf-8")
		os.replace(part, folder / NOTES)

	if jobs:
		with ProcessPoolExecutor(jobs, initializer=be_polite) as pool:
			for (path, _, check, _), got in zip(todo, pool.map(one, [makers[k] for _, k, _, _ in todo], [source / p for p, _, _, _ in todo], [f for _, _, _, f in todo])):
				done(path, check, got)
	else:
		for path, kind, check, place in todo:
			done(path, check, one(makers[kind], source / path, place))
	judge_doubles({path: check for path, _, check, _ in todo})
	keep_notes()
	return results


def main(argv: Optional[Sequence[str]] = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("source", type=Path)
	ap.add_argument("folder", type=Path)
	ap.add_argument("--jobs", type=int, default=6)
	ap.add_argument("--only", default="*")
	ap.add_argument("--bones", type=int, default=people_pack.USUAL_BONES, choices=range(4, people_pack.MOST_BONES + 1), help="as tools/people_pack.py")
	a = ap.parse_args(argv)
	try:
		makers = {**MAKERS, "figure": functools.partial(make_figure, bones=a.bones), "scene": functools.partial(make_scene, bones=a.bones), "spell": functools.partial(make_spell, bones=a.bones)}
		results = run(a.source, a.folder, makers, a.jobs, a.only, f"{made_by()}-{a.bones}")
	except (RoomError, OSError) as e:
		print(f"FAILED: {e}", file=sys.stderr)
		return 2
	for kind in MAKERS:
		mine = {p: r for p, r in results.items() if kind_of(Path(p).name) == kind}
		if not mine and results:
			continue   # a folder without scenes needs no line about them
		sizes = sorted(((sum(r.packs.values()), p) for p, r in mine.items() if r.packs), reverse=True)
		bad = {p: r.error for p, r in mine.items() if r.error}
		print(f"{kind}s: {len(mine)}, {sum(1 for r in mine.values() if r.packs and r.fresh)} made, {sum(1 for r in mine.values() if not r.fresh)} as they were, {len(bad)} failed; {sum(s for s, _ in sizes)} bytes"
			+ (f", the biggest {sizes[0][0]} ({sizes[0][1]}), the middle one {sizes[len(sizes) // 2][0]}" if sizes else ""))
		why = collections.defaultdict(list)
		for p, e in bad.items():
			why[re.sub(r"\d+", "#", e.replace(Path(p).name, "<file>"))].append(p)
		for e, ps in sorted(why.items(), key=lambda x: -len(x[1])):
			print(f"  {len(ps)} x {e[:200]}: {', '.join(ps[:4])}{' ...' if len(ps) > 4 else ''}")
	return 1 if any(r.error for r in results.values()) else 0


if __name__ == "__main__":
	sys.exit(main())
