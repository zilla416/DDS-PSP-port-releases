#!/usr/bin/env python3
"""Turns a story scene's file (event/.../E606_001.PM1) or an event's bundle (event/.../scr/e802.be) into packs for the PSP: its own room and its figures.

  python tools/scene_pack.py <scene.PM1 or bundle.be> <folder for packs, outside this repo> [--bones 4]

💡 Like a travelling theatre: the lorry brings its own scenery and its own actors. The game does not use the room and the people that are in the town already.

What is in the file (decomp/include/evt_polygon_movie.h PmdHeader and PmdEntry, decomp/src/dds1/event/evtPolygonMovie.c evtPolygonMovieInitWork, decomp/src/dds1/game/code_00235270.c evtPopulateViewerTimelineFromMovie):
  0     16 bytes, with "PMD1" at 8; the number of parts, a version; 8 bytes
  32    for each part 16 bytes: its type, the size of one element, a value, where it lies
  2     the scene's room, when it has one: then 10 is a room file's F1 part, 11 its F2, 12 its TBN (the textures)
  3     value: how many figures; for each 32 bytes: a name's number, a word, two model numbers, where it lies, how long it is, in which turn it is loaded, a word. There lies a whole model file, as model/*.PB
A bundle holds the same parts in another list (decomp/include/evt_event_pack.h; evtRegistBEField and evtInitMotionSeProcess in decomp/src/dds1/event/evtEventPack.c take them out). The save terminal is one, e802:
  0     16 bytes, with "BE  " at 8; the number of parts at 16
  32    for each part 32 bytes: its type, its size, a number, where it lies, its own number, the number of the room it belongs to, 4 bytes, a word
  1     the room's name (area and room); of the parts that belong to it 2 is F1, 3 is F2, 4 is TBN
  5     a whole model file, as model/*.PB. The others: a script, sounds of a motion, and 7 and 8, which the decomp has no name for. An effect in one of them can bring lit models (e809.be, e912.be), as a spell
        does (tools/spell_pack.py): they are numbered behind the figures.
The packs: <name>.room for the room, <name>_NN.body and <name>_NN.room for figure NN (platform/psp/room_draw.c on_file asks for them when the game finds the file).
"""
from __future__ import annotations

import argparse
import collections
import re
import struct
import sys
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
	sys.path.insert(0, str(ROOT))
from tools import people_pack, spell_pack  # noqa: E402

room_pack = people_pack.rp   # its errors are of that copy's type
HEAD, PART, FIGURE = 32, 16, 32
BUNDLE_PART = 32   # EvtPackEntry
ROOM_VERSION, OLDER_ROOMS = 23, (20, 21)   # the decomp's reader takes only the first; 13 scenes have an older one, and their models read the same
MOST_FIGURES = 16   # as SCENE_FIGURES in platform/psp/room_draw.c; the disc's fullest scene has 12


class SceneError(room_pack.RoomError):
	pass


class Scene(NamedTuple):
	room: Optional[Tuple[bytes, bytes]]   # F1 and TBN
	figures: List[bytes]


def take_apart(data: bytes) -> Scene:
	"""A scene's file or a bundle: its first bytes tell which."""
	return bundle_apart(data) if data[8:12] == b"BE  " else movie_apart(data)


def piece_of(data: bytes, at: int, size: int, what: str) -> bytes:
	if size <= 0 or at < HEAD or at + size > len(data):
		raise SceneError(f"{what} lies outside the file")
	return data[at:at + size]


def bundle_apart(data: bytes) -> Scene:
	count = struct.unpack_from("<i", data, 16)[0] if len(data) >= HEAD else -1
	if not 0 <= count <= (len(data) - HEAD) // BUNDLE_PART:
		raise SceneError(f"{count} parts do not fit into the file")
	areas, parts, figures = [], {}, []
	for k, (kind, size, _, at, own, owner, _, _) in enumerate(struct.iter_unpack("<3iI4i", data[HEAD:HEAD + BUNDLE_PART * count])):
		if kind == 1:
			areas.append(own)
		elif kind in (2, 3, 4):
			parts[owner, kind] = (at, size, f"part {k}")   # of two the game takes the last
		elif kind == 5:
			figures.append(piece_of(data, at, size, f"part {k}"))
	if len(areas) > 1:
		raise SceneError(f"{len(areas)} rooms in one bundle, one is known")
	if len(figures) > MOST_FIGURES:
		raise SceneError(f"{len(figures)} figures, the PSP asks for {MOST_FIGURES} at most")
	if areas and not all((areas[0], kind) in parts for kind in (2, 3, 4)):
		return Scene(None, figures)   # the game takes no such room either (evtRegistBEField)
	return Scene(tuple(piece_of(data, *parts[areas[0], kind]) for kind in (2, 4)) if areas else None, figures)


def movie_apart(data: bytes) -> Scene:
	def piece(at: int, size: int, what: str) -> bytes:
		return piece_of(data, at, size, what)

	if len(data) < HEAD or data[8:12] != b"PMD1":
		raise SceneError("no scene file")
	count = struct.unpack_from("<i", data, 16)[0]
	if not 0 <= count <= (len(data) - HEAD) // PART:
		raise SceneError(f"{count} parts do not fit into the file")
	parts = {row[0]: row[1:] for row in struct.iter_unpack("<4I", data[HEAD:HEAD + PART * count])}
	room = None
	if 2 in parts:
		if 10 not in parts or 12 not in parts:
			raise SceneError("a scene's room without its parts")
		room = tuple(piece(parts[k][2], parts[k][0], f"part {k}") for k in (10, 12))
	figures: List[bytes] = []
	if 3 in parts and parts[3][1]:
		if parts[3][1] > MOST_FIGURES:
			raise SceneError(f"{parts[3][1]} figures, the PSP asks for {MOST_FIGURES} at most")
		for k, row in enumerate(struct.iter_unpack("<4iIiii", piece(parts[3][2], FIGURE * parts[3][1], "the list of figures"))):
			figures.append(piece(row[4], row[5], f"figure {k}"))
	return Scene(room, figures)


def room_part(data: bytes) -> bytes:
	"""The room's F1 part without the zeros behind it: in the scene's file it fills whole 16 bytes, and the reader takes only the size that is in its head (tools/game_files.py room_end)."""
	if len(data) < 64:
		raise SceneError("a room part that is too short")
	size = sum(struct.unpack_from("<2I", data, 12))   # its data, then its list of moved words
	if not len(data) - 16 < size <= len(data) or any(data[size:]):
		raise SceneError(f"a room part of {len(data)} bytes that says {size}")
	version = struct.unpack_from("<I", data)[0]
	return (struct.pack("<I", ROOM_VERSION) if version in OLDER_ROOMS else data[:4]) + data[4:size]


def numbered_pictures(textures: bytes) -> Dict[int, people_pack.Texture]:
	"""The pictures of a room's texture part that have a number: a figure of the scene may have only a stand-in for one (E651_001, number 1531: all its things want that one)."""
	try:
		return {t.shared: t for t in people_pack.read_textures(textures[16:]) if t.shared and t.rgba}   # behind the packet's own head
	except (people_pack.PeopleError, people_pack.tmx.TmxError, struct.error, ValueError):
		return {}   # the room itself is refused then, with its reason


def models_besides(data: bytes, figures: Sequence[bytes]) -> List[bytes]:
	"""The models of a bundle that lie in none of its figures."""
	return [m for m in spell_pack.models_of(data) if not any(m[:-len(spell_pack.END)] in f for f in figures)]


def share_out(people: Sequence, lent: Dict[int, people_pack.Texture]) -> list:
	"""The room's pictures for the figures that have a stand-in. On the PSP all figures look into each other's packs for a number, so one of them gets it, and nobody when a figure has the picture itself.
	Things go into a pack of the room's kind, which knows no numbers: those get their own copy, and it has none, else a person's pack would be made for it."""
	there = {t.shared for who in people if isinstance(who, people_pack.Person) for t in who.textures if t.rgba}
	out = []
	for who in people:
		if isinstance(who, people_pack.Person):
			who = people_pack.lend(who, {n: t._replace(shared=0) for n, t in lent.items()} if who.things else {n: t for n, t in lent.items() if n not in there})
			there |= {t.shared for t in who.textures if t.rgba}
		out.append(who)
	return out


def make(source: Path, folder: Path, bones: int = people_pack.USUAL_BONES) -> List[Tuple[str, dict]]:
	"""All packs of one scene: their names and what is in them. A figure or a room that cannot be made is counted with its reason, the others are made: a scene with one gap is better than none."""
	source = Path(source)
	data = source.read_bytes()
	try:
		scene = take_apart(data)
	except SceneError as e:
		raise SceneError(f"{source}: {e}") from e
	made: List[Tuple[str, dict]] = []
	missing: Dict[str, int] = collections.Counter()
	if scene.room:
		name = source.stem + ".room"
		try:
			made.append((name, room_pack.write_pack(folder / name, room_pack.room_of(room_part(scene.room[0]), scene.room[1], source))))
		except room_pack.RoomError as e:
			missing["NOT MADE: the room, " + str(e).split(": ", 1)[-1]] += 1
	lent = numbered_pictures(scene.room[1]) if scene.room else {}
	people: List[Union[people_pack.Person, people_pack.PeopleError]] = []
	for k, figure in enumerate(scene.figures):
		try:
			people.append(people_pack.person_of(figure, f"{source.stem}_{k:02d}"))
		except people_pack.PeopleError as e:
			people.append(e)
	for one in models_besides(data, scene.figures) if data[8:12] == b"BE  " else []:
		try:
			who = people_pack.person_of(one, source.name)
			if who.skins:   # what has no light is drawn from the game's own lists, with the effect's own way of mixing
				people.append(who._replace(things=[]))
		except people_pack.PeopleError as e:
			people.append(e)
	if len(people) > MOST_FIGURES:
		missing[f"NOT MADE: more models than the PSP asks for, {MOST_FIGURES} at most"] = len(people) - MOST_FIGURES
	for k, who in enumerate(share_out(people[:MOST_FIGURES], lent)):
		name = f"{source.stem}_{k:02d}"
		try:
			if isinstance(who, people_pack.PeopleError):
				raise who
			made += people_pack.make_packs(who, name, folder, bones, True)
		except people_pack.PeopleError as e:
			missing["NOT MADE: " + re.sub(r"\b[0-9a-f]{8}\b", "#", str(e).split(": ", 1)[-1])] += 1
	if not made:
		raise SceneError(f"{source}: nothing to draw in it" + "".join(f", {n} {what}" for what, n in missing.items()))
	made[0][1].update(missing)
	return made


def main(argv: Optional[Sequence[str]] = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("scene", type=Path)
	ap.add_argument("folder", type=Path)
	ap.add_argument("--bones", type=int, default=people_pack.USUAL_BONES, choices=range(4, people_pack.MOST_BONES + 1), help="as tools/people_pack.py")
	a = ap.parse_args(argv)
	try:
		a.folder.mkdir(parents=True, exist_ok=True)
		made = make(a.scene, a.folder, a.bones)
	except (room_pack.RoomError, people_pack.PeopleError, OSError) as e:
		print(f"FAILED: {e}", file=sys.stderr)
		return 1
	for name, counts in made:
		print(f"{name}: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
	return 0


if __name__ == "__main__":
	sys.exit(main())
