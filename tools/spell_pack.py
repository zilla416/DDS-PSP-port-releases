#!/usr/bin/env python3
"""Turns the lit models of a spell's file (sobed/*.BED) or of the battle's own effects (battle/SYSEFF.LB, an archive of such files) into packs for the PSP.

  python tools/spell_pack.py <spell.BED or SYSEFF.LB> <folder for packs, outside this repo> [--bones 4]

💡 Like a magician's trunk: most of it is coloured paper that needs no lamp. Only the few solid props have to be lit, and those get a photo of their own.

A spell is mostly flat pictures and unlit meshes: platform/psp/flat_draw.c takes those from the game's own drawing lists, so they need no pack. A model with light is another matter: the PS2's vector chip
lights it, and here the PSP's chip does that from a pack, as it does for people (tools/people_pack.py). Without one platform/psp/slips.h lights the meshes corner by corner, which is slower.
What is in the file: "BED300", a table of what happens when, and between other things whole models as in model/*.PB: a packet with pictures (TXP0), then one with the model (MD00). The decomp has no layout of
the table yet, so the models are looked for by their two packets. A wrong find does no harm: on the PSP a piece is found by the sum of its bytes, never by its place.
The packs: <name>_NN.body, numbered from 0 without a gap (platform/psp/room_draw.c on_spell asks until one is not there). A file with nothing to light gives none.
"""
from __future__ import annotations

import argparse
import collections
import re
import struct
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
	sys.path.insert(0, str(ROOT))
from tools import people_pack  # noqa: E402

lb = people_pack.rp.lb
MODEL, PICTURES = 6, 9   # the kinds of the two packets, as in every model/*.PB
END = b"\xFF" * 16       # behind the last packet: people_pack.packets stops there
MOST_MODELS = 8          # as SPELL_MODELS in platform/psp/room_draw.c; the disc's fullest spell has 6 lit ones


def models_of(data: bytes) -> List[bytes]:
	"""Each model with its pictures, as a file of its own. One without pictures of its own is left out: 217 of the disc's 612. 12 of those have light, in 7 spells: platform/psp/slips.h lights them itself (kb/flubs/F27-the-model-without-pictures.md)."""
	starts = {}   # where the pictures end, and so the model begins: where they begin
	for m in re.finditer(b"TXP0", data):
		at = m.start() - 8
		if at < 0 or at % 16 or data[at] != PICTURES or at + 20 > len(data):
			continue
		end = at + people_pack.first_texture(data[at + 16:at + 20])
		while data[end + 8:end + 12] == b"TMX0" and (step := struct.unpack_from("<I", data, end + 4)[0]) >= 0x40:
			end = at + people_pack._up(end + step - at, 64)
		starts[end] = at
	out = []
	for m in re.finditer(b"MD00", data):
		at = m.start() - 8
		if at not in starts or data[at] != MODEL:
			continue
		end = at + struct.unpack_from("<I", data, at + 4)[0]
		if at + 16 <= end <= len(data):
			out.append(data[starts[at]:end] + END)
	return out


def all_models(data: bytes, suffix: str, extension: Callable = lambda e: e.extension) -> List[bytes]:
	"""suffix: .LB is an archive with such files in it."""
	if suffix.lower() != ".lb":
		return models_of(data)
	try:
		return [m for e in lb.parse_archive(data).entries if extension(e) == "BED" for m in models_of(lb.entry_data(e))]
	except lb.LbError as e:
		raise people_pack.PeopleError(f"no archive: {e}") from e


def make(source: Path, folder: Path, bones: int = people_pack.USUAL_BONES) -> List[Tuple[str, dict]]:
	"""All packs of one file: their names and what is in them. A model that cannot be made is counted with its reason, the others are made."""
	source = Path(source)
	missing: Dict[str, int] = collections.Counter()
	lit: Dict[frozenset, people_pack.Person] = {}   # by what is in it: the same model can be there twice
	def failed(e: people_pack.PeopleError) -> None:
		missing["NOT MADE: " + re.sub(r"\b[0-9a-f]{8}\b", "#", str(e).split(": ", 1)[-1])] += 1
	for data in all_models(source.read_bytes(), source.suffix):
		try:
			who = people_pack.person_of(data, source.name)
			if who.skins:   # the others have nothing to light
				lit.setdefault(frozenset(s.name for s in who.skins), who)
		except people_pack.PeopleError as e:
			failed(e)
	if len(lit) > MOST_MODELS:
		raise people_pack.PeopleError(f"{source.name}: {len(lit)} lit models, the PSP asks for {MOST_MODELS} at most")
	made: List[Tuple[str, dict]] = []
	for who in lit.values():
		name = f"{source.stem}_{len(made):02d}.body"
		try:
			made.append((name, people_pack.write_pack(folder / name, who, bones, True)))
		except people_pack.PeopleError as e:
			failed(e)
	if missing and not made:
		raise people_pack.PeopleError(f"{source.name}: " + ", ".join(f"{n} {what}" for what, n in missing.items()))
	if made:
		made[0][1].update(missing)
	return made


def main(argv: Optional[Sequence[str]] = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("spell", type=Path)
	ap.add_argument("folder", type=Path)
	ap.add_argument("--bones", type=int, default=people_pack.USUAL_BONES, choices=range(4, people_pack.MOST_BONES + 1), help="as tools/people_pack.py")
	a = ap.parse_args(argv)
	try:
		a.folder.mkdir(parents=True, exist_ok=True)
		made = make(a.spell, a.folder, a.bones)
	except (people_pack.PeopleError, OSError) as e:
		print(f"FAILED: {e}", file=sys.stderr)
		return 1
	for name, counts in made or [(a.spell.name, {"lit models": 0})]:
		print(f"{name}: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
	return 0


if __name__ == "__main__":
	sys.exit(main())
