#!/usr/bin/env python3
"""Turns the people and things of one model file of the game (.PB) into packs the PSP's graphics chip can draw as they are (kb/adr/0004, kb/game/psp-people.md).

  python tools/people_pack.py <person>.PB <folder>        writes <person>.body (skins) or <person>.room (things without normals, room_pack.py's format), or both. A pack holds game data: it never goes into the repo, and this tool refuses to put it there

What the PS2's main CPU does for each corner is a sum over 1 to 4 bones: weight x (the corner's place in that bone's own space, through the bone's matrix). The file holds the place once for
each bone. The chip wants one place for all bones. So the tool looks for the pose the skin was made in: one map a bone that puts all places of a corner on one spot (solve_bones). The pack holds
that one place, and for each bone the way back into its own space; the PSP multiplies that with the bone's matrix. All numbers are little-endian. Which pieces, by the record's number:
  7, 8  2 to 4 bones, or one: read as port/overrides/dds1/sdfCorePacketGen.c reads them
  1, 2  a mesh made ready for the vector chip, on one bone (with normals; without them it is a thing) or on 2 to 4 (the player's fingers). The piece's name is that of the mesh, as in room_pack.py
  5, 3  a face with other shapes to go to, built by the CPU or ready-made. The pieces hold its resting shape. All parts of such a record are one sewn mesh of their own, and a
        table says where each of its corners is in the game's record: the PSP adds the other shapes from there, so they are not in the pack

A person is about 100 small pieces, and each costs the PSP's CPU a drawing of its own. So the pack holds them a second time, sewn together (sew): all pieces of one material whose bones fit in
one drawing (the chip takes 8) are one mesh, with the same triangles. A piece that is hidden in the game is drawn the old way with its neighbours, so both forms are needed. The crowd's files hold
each person twice, the second time lighter: the game's own level of detail, the high half of a list's number (sdfModelBuildNodeResourcePackets compares it with the model's lodIndex).

  header   128 bytes: "DDSBODY2", then 32-bit numbers: file bytes, pieces, bones, bytes of corners, corner numbers, textures, where the five tables begin; then floats: texture place scale 2,
           shift 2 (number / 32768 * scale + shift); then the sewn meshes: how many, where they begin, members, where they begin, bytes of their corners, where, their corner numbers, where;
           then the faces: how many, where they begin, sources, where they begin; 3 x 0
  piece    48 bytes, in the order of its name: name, bytes of the game's record, where its corners begin (bytes), corners, first corner number, corner numbers, texture (0xFFFFFFFF: none),
           flags (STRIP and the three lines under it), 4 rows in the table of bones (16 bit), bones (16 bit), filling, its colour (4 x 8 bit, 0x80 is as it is) when TINTED
  bone     64 bytes: the bone's number in the model, 3 x filling, then 4 rows of 3 floats: from the pack's place / 32768 into the bone's own space
  corner   weights (8 bit each, 128 is one; none for one bone; filled to 2 bytes), texture place 2 x 16 bit, normal 3 x 8 bit signed, filling, place 3 x 16 bit signed: the order of PSPSDK's
           sceGuDrawArray, and platform/psp/getest/scene.h pp_layout's
  sewn     64 bytes: as a piece from its corners to its flags, 8 rows in the table of bones (16 bit), then 16 bit each: bones, the game's list number, its material's number, members; the first
           member (32 bit), its colour, filling. A member is a piece's place in the table of pieces (16 bit)
  face     48 bytes: its sewn mesh, its parts (16 bit each), its first source, 3 rows of 3 floats: from a step in the bone's own space to the pack's numbers for a place, then one float: times that for a normal's
  sources  16 bit each, for each part, in the order of the mesh's corners: how many corners the part has in the game's record, how many of the mesh's come from it, and which those are
  texture  24 bytes: width, height (16 bit), bits a dot (16 bit; 0: the dots are another file's texture with the same shared number), notes as in room_pack.py, palette, dots, shared number, filling

NEW: no human-made example to follow. Needs numpy.
"""
from __future__ import annotations

import argparse
import collections
import math
import struct
import sys
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import room_pack as rp  # noqa: E402
import game_files  # noqa: E402

fld = tmx = game_files   # as in room_pack.py

MAGIC = b"DDSBODY2"
HEADER = struct.Struct("<8s11I4f12I12x")
PIECE = struct.Struct("<8I6HI")
BONE = struct.Struct("<I12x12f")
TEXTURE = struct.Struct("<4H4I")
SEWN = struct.Struct("<6I12H2I8x")
FACE = struct.Struct("<2HI10f")
MOST_BONES = 8           # in one drawing: PSPSDK pspgu.h GU_WEIGHTS and sceGuBoneMatrix (0 to 7)
USUAL_BONES = 4          # the chip draws faster with this many: 36.0 ms a picture, with 8 38.0, on the PSP Go (trip 10, kb/game/psp-people.md section 6)
STRIP = 1                # one joined strip, else loose triangles
TWO_SIDED = 2            # the record's own 0x4000: the PS2 draws its backs too (sdfCorePacketGen)
SECOND_TEXTURE = 4       # its 0x1000: a second texture on top, not in the pack
TINTED = 8               # its 0x800 in a ready-made one: the corners have a colour of their own, here one for the whole piece
NO_TEXTURE = rp.NO_TEXTURE
MOST_TEXTURES = 24       # as TEXTURES in platform/psp/people.c, which does not take a pack with more: nine demons were not there (it was 16, and nothing here said so)
MOST_OFF = 0.2           # length units a corner's bones may disagree in the found pose, a port choice: a thousandth of a figure, less than a dot of the PSP's screen. People are about 170 tall, their worst is 0.0023 (f_em_f2.PB). 5 enemies have 0.05 to 0.19, the next is 0.41 and is refused
NEARLY = 3.0             # as MOST_OFF for a story scene's figure whose skin fits no pose exactly (near_pose): a figure that is a dot or two off at a joint is better than none. Their worst is 2.7
FIRMER = 1, 10, 100, 1000   # port choice: how much firmer than in solve_bones the resting pose may hold
MOST_LOOSE = .25         # port choice: the share of a figure's corners that may follow one bone alone (loosened). More, and it is no longer that figure
LOOSER = 40              # port choice: so many turns at most to find them
Map = np.ndarray         # 4 rows of 3: a place as a row times the first three, plus the fourth


class PeopleError(ValueError):
	pass


class Skin(NamedTuple):
	name: int                 # rp.name_of the record's bytes
	bytes: int
	kind: int                 # the record's number
	bones: Tuple[int, ...]
	places: List[list]        # a list for each bone
	weights: List[list]
	normals: List[list]
	uv: List[tuple]
	triangles: List[tuple]
	texture: int
	flags: int
	moves: Sequence[tuple] = ()   # a face's other shapes, each what is added to its places and to its normals, in the bone's own space
	tint: Tuple[int, ...] = ()    # a colour for all corners, times the light and the material's: red, green, blue, see-through; 0x80 is as it is. Empty: none
	uneven: int = 0           # how far the game's corners are from it at most


class Texture(NamedTuple):
	width: int
	height: int
	rgba: bytes               # empty: only a stand-in for the shared one
	shared: int               # its number for other files, or 0


class Use(NamedTuple):
	"""a piece as one of the model's lists has it"""
	level: int                # the list's number: 0, or with the level of detail in its high half
	material: int
	name: int                 # the piece's
	record: int = 0           # where the game's record lies in the file


class Sewn(NamedTuple):
	level: int
	material: int
	bones: Tuple[int, ...]
	pieces: List[Skin]
	face: bool = False        # all parts of one record with other shapes, in their order


class Person(NamedTuple):
	skins: List[Skin]
	rest: Dict[int, Map]      # each bone's place in the file's resting pose
	textures: List[Texture]
	things: List[rp.Piece] = []   # ready-made meshes with their own corner colours, drawn as a room's pieces are
	uses: List[Use] = []


def _up(n: int, to: int = 16) -> int:
	return (n + to - 1) & -to


# ---- the file ----
def first_texture(part: bytes) -> int:
	"""Where the first texture lies, from the start of its packet: behind a table with 4 bytes for each one (decomp src/dds1/game/code_002EEA18.c:47-60). part: the packet without its 16 bytes."""
	return struct.unpack_from("<I", part)[0] * 4 + 0x53 & ~0x3F


def packets(data: bytes) -> Dict[str, bytes]:
	"""The parts by their tag. The crowd's texture part still says its size from before its shared textures were cut out, so that part is walked, texture by texture."""
	at, out = 0, {}
	while at + 16 <= len(data) and data[at] != 0xFF:
		size, tag = struct.unpack_from("<I4s", data, at + 4)
		end = at + size
		if tag == b"TXP0":
			end = at + first_texture(data[at + 16:at + 20].ljust(4, b"\0"))
			while data[end + 8:end + 12] == b"TMX0":
				step = struct.unpack_from("<I", data, end + 4)[0]
				if step < 0x40:
					raise PeopleError("a texture without a size")
				end = _up(end + step, 64)
		if size < 16 or end > len(data) or not tag.rstrip(b"\0").isalnum():
			raise PeopleError(f"no part of a model file at {at:#x}")
		out[tag.rstrip(b"\0").decode("ascii", "replace")] = data[at + 16:end]
		at = _up(end, 64)
	return out


def read_textures(part: bytes) -> List[Texture]:
	"""A 8 x 8 picture with a number stands for the texture with that number in another file (100 and 101 lie in player_a.PB, 200 in tribe02.PB)."""
	out, at = [], first_texture(part) - 16   # the part begins 16 bytes into its packet
	while part[at + 8:at + 12] == b"TMX0":
		size = struct.unpack_from("<I", part, at + 4)[0]
		_, clut, width, height, dots, mips = struct.unpack_from("<BBHHBB", part, at + 16)
		shared = struct.unpack_from("<I", part, at + 28)[0]
		if shared and (width, height) == (8, 8):
			out.append(Texture(width, height, b"", shared))
		else:
			body = part[at + 0x40:at + size]
			if len(body) != tmx.pixel_bytes(width, height, dots, mips, clut):
				raise PeopleError(f"texture {len(out)} has the wrong size")
			out.append(Texture(*rp.fit((width, height, tmx.pixels(body, width, height, dots, clut))), shared))
		at = _up(at + 16 + size, 64) - 16
	return out


def lend(who: Person, pictures: Dict[int, Texture]) -> Person:
	"""The stand-ins whose number is among these pictures get the picture itself."""
	return who._replace(textures=[t if t.rgba else pictures.get(t.shared, t) for t in who.textures])


def turn(x: float, y: float, z: float) -> np.ndarray:
	"""x first, then y, then z: right when the resting pose puts the skin's corners together (tools/tests/test_people_pack.py, the owner's people)."""
	cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
	return np.array([[1, 0, 0], [0, cx, sx], [0, -sx, cx]]) @ np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]]) @ np.array([[cz, sz, 0], [-sz, cz, 0], [0, 0, 1]])


def resting(items: Sequence[fld.ModelItem]) -> Dict[int, Map]:
	out: Dict[int, Map] = {}
	for it in items:
		m = np.vstack([np.diag(it.scale[:3]) @ turn(*it.rotation), it.position[:3]])
		if it.parent >= 0:
			if it.parent not in out:
				raise PeopleError("a bone before its parent")
			up = out[it.parent]
			m = np.vstack([m[:3] @ up[:3], m[3] @ up[:3] + up[3]])
		out[it.node_id] = m
	return out


def _batches(data: bytes, at: int, end: int) -> List[List[Tuple[int, List[tuple]]]]:
	"""A stream for the PS2's unpacker: the rows of each unpack command with its form (EE manual's VIF codes, as tools/game_files.py reads them), a new batch after each start of a program."""
	out: List[list] = [[]]
	while at < end:
		word = struct.unpack_from("<I", data, at)[0]
		at += 4
		command, count = word >> 24 & 0x7F, word >> 16 & 0xFF or 256
		if command & 0x60 == 0x60:
			wide, kind = (command >> 2 & 3) + 1, command & 3
			if kind == 3:
				raise PeopleError("a packed colour in a skin")
			form = "<" + "fHB"[kind] * wide
			out[-1].append((command & 15, [struct.unpack_from(form, data, at + i * struct.calcsize(form)) for i in range(count)]))
			at += _up(count * struct.calcsize(form), 4)
		elif command in (0x14, 0x17):                          # start a program, go on with it
			out.append([])
		elif command not in (0x00, 0x01, 0x10, 0x11, 0x13):   # nothing, cycle, three kinds of waiting
			raise PeopleError(f"command {command:#x} in a skin's stream")
	return out


V2, V3, V4, V4_HALF, V4_BYTE = 4, 8, 12, 13, 14   # the forms: so many floats, or four small numbers


def _rows(data: bytes, at: int, end: int) -> List[list]:
	return [rows for batch in _batches(data, at, end) for form, rows in batch if form in (V2, V3, V4)]


def read_skin(data: bytes, at: int, texture_of: Dict[int, int]) -> Skin:
	"""One record 7 or 8: four words of 16 bit at 0x10 (triangles, corners, flags, form), a 7's bones, the triangles, then the corners in parts of 24 at most."""
	kind, (material,) = data[at], struct.unpack_from("<H", data, at + 6)
	faces, count, notes, _ = struct.unpack_from("<4H", data, at + 16)
	here, bones = at + 24, ()
	if kind == 7:
		n = struct.unpack_from("<H", data, here)[0]
		if not 2 <= n <= 4:
			raise PeopleError(f"a piece with {n} bones")
		bones = struct.unpack_from(f"<{n}H", data, here + 2)
		here += 2 + 2 * n
	here = _up(here)
	triangles = [struct.unpack_from("<3H", data, here + 6 * i) for i in range(faces)]
	here = _up(here + 6 * faces)
	n = max(1, len(bones))
	places, weights, normals, uv = [[] for _ in range(n)], [[] for _ in range(n)], [[] for _ in range(n)], []
	while len(uv) < count:
		part = min(24, count - len(uv))
		size = _up(part * (n * 28 + 8) + n * 12 + 0x14) if bones else _up(part * 0x20 + 0x1C)   # nodeBytes and extraBytes there
		rows = _rows(data, here, here + size)
		if [len(r) for r in rows] != [part] * (2 * n + 1) or len(rows[-1][0]) != 2:
			raise PeopleError("a skin's stream of another form")
		for j in range(n):
			places[j] += [r[:3] for r in rows[2 * j]]
			weights[j] += [r[3] if bones else 1.0 for r in rows[2 * j]]
			normals[j] += rows[2 * j + 1]
		uv += rows[-1]
		here += size
	if any(i >= count for t in triangles for i in t):
		raise PeopleError("a triangle without its corner")
	return Skin(rp.name_of(data[at:here]), here - at, kind, tuple(bones), places, weights, normals, uv, triangles, texture_of.get(material, NO_TEXTURE),
		(TWO_SIDED if notes & 0x4000 else 0) | (SECOND_TEXTURE if notes & 0x1000 else 0))


def read_ready_skin(data: bytes, at: int, texture_of: Dict[int, int]) -> Skin:
	"""One record 2: a mesh made ready for the vector chip, with 2 to 4 bones. For each group of corners a batch for each bone, with the corners in that bone's space; the last one also has the
	triangles and the texture places (sdfModelSetOneSkinDrawPacket sends the bones' matrices, 7 rows each, in the record's order). Texture places: two numbers, or four when it has a second texture
	(the story scenes' faces; the first two are the first texture's), or none. Notes 0x800: one more row, a colour for each corner (the enemies 050 and 058, E651_001). It is times the material's
	(DDS-port port/render/vu1_g1_rigid.inc, the vertex colours; tools/tests/test_vu1_g1_vcol.py there). In both enemies all corners of a piece have the same one; else the piece gets their middle."""
	_, packed, packet, n = struct.unpack_from("<4I", data, at)
	if not 2 <= n <= 4:
		raise PeopleError(f"a ready-made piece with {n} bones")
	bones, size = struct.unpack_from(f"<{n}H", data, at + 16), (packed & 0xFFFF) * 16
	batches = [b for b in _batches(data, packet, packet + size) if b]
	places, weights, normals, uv, triangles, flags, bare, colours = [[] for _ in range(n)], [[] for _ in range(n)], [[] for _ in range(n)], [], [], 0, False, []
	if not batches or len(batches) % n:
		raise PeopleError("a ready-made skin without a batch for each bone")
	for i, batch in enumerate(batches):
		j, last = i % n, i % n == n - 1
		forms = [form for form, _ in batch]
		if forms[0] != V4_HALF:
			raise PeopleError("a ready-made skin of another form")
		faces, count, notes, program = batch[0][1][0]
		on = [] if not notes & 0x10 else [V4] if notes & 0x1000 else [V2]   # 0x10: it has a texture, 0x1000: and a second one (sdfCorePacketGen's notes)
		coloured = [V4_BYTE] if notes & 0x800 else []
		if forms != ([V4_HALF, V4_BYTE, V4, V3, *on, *coloured] if last else [V4_HALF, V4, V3]):
			raise PeopleError("a ready-made skin of another form")
		if program & 0x1F != 7 * j or any(len(rows) != count for form, rows in batch if form in (V2, V3, V4)):   # which matrix: 7 rows a bone
			raise PeopleError("a ready-made skin whose bones are in another order")
		if last:
			triangles += [tuple(len(uv) + k for k in t[:3]) for t in batch[1][1]]
			uv += [r[:2] for r in batch[4][1]] if on else [(0.0, 0.0)] * count
			bare = bare or not on
			colours += batch[-1][1] if coloured else []
			if coloured and len(batch[-1][1]) != count:
				raise PeopleError("a ready-made skin without a colour for each corner")
			if len(batch[1][1]) != faces or any(k >= count for t in batch[1][1] for k in t[:3]):
				raise PeopleError("a triangle without its corner")
			flags |= (TWO_SIDED if notes & 0x4000 else 0) | (SECOND_TEXTURE if notes & 0x1000 else 0)
		places[j] += [r[:3] for r in batch[2 if last else 1][1]]
		weights[j] += [r[3] for r in batch[2 if last else 1][1]]
		normals[j] += batch[3 if last else 2][1]
	if any(len(p) != len(uv) for p in places):
		raise PeopleError("a ready-made skin whose bones have other corners")
	if colours and len(colours) != len(uv):
		raise PeopleError("a ready-made skin with colours for a part of its corners")
	tint = tuple(round(sum(c[k] for c in colours) / len(colours)) for k in range(4)) if colours else ()
	uneven = max((abs(c[k] - tint[k]) for c in colours for k in range(4)), default=0)
	return Skin(rp.name_of(data[packet:packet + size]), size, 2, tuple(bones), places, weights, normals, uv, triangles, NO_TEXTURE if bare else texture_of.get(packed >> 16, NO_TEXTURE), flags, (), tint, uneven)


def read_shaped(data: bytes, at: int, node: int, texture_of: Dict[int, int]) -> Skin:
	"""One record 5, a face with other shapes: head, triangles, then for each shape all places and all normals, then the texture places (sdfCorePacketGen, "morphed"). The first shape is the
	resting one, the others are what is added to it. A record 4 is the same with one shape and maybe no texture ("rigid" there). The piece's name is over the bytes up to the end of the first shape."""
	kind, (material,), (shapes,) = data[at], struct.unpack_from("<H", data, at + 6), struct.unpack_from("<H", data, at + 8)
	faces, count, notes, form = struct.unpack_from("<4H", data, at + 16)
	if kind == 4:
		shapes = 1
	hung = form & 0x800   # on bones of its own, as a record 7: their numbers, the triangles, then for each bone all places with their share and all normals (scene 623)
	if hung:
		shapes = 1
	if form not in ((0x9E0, 0x8E0) if hung else (0x1E0, 0xE0) if kind == 4 else (0x11E0,)) or not shapes or not count:   # 0x1000 shapes, 0x100 texture places, 0x80 normals, 0x20 triangles
		raise PeopleError(f"a face of another form, {form:#x}")
	bones = (node,)
	if hung:
		n = struct.unpack_from("<H", data, at + 24)[0]
		if not 1 <= n <= 4:
			raise PeopleError(f"a piece with {n} bones")
		bones = struct.unpack_from(f"<{n}H", data, at + 26)
	here = _up(26 + 2 * len(bones)) + at if hung else at + 32
	triangles = [struct.unpack_from("<3H", data, here + 6 * i) for i in range(faces)]
	if any(i >= count for t in triangles for i in t):
		raise PeopleError("a triangle without its corner")
	here = _up(here + 6 * faces - at) + at
	if hung:
		stride = _up(16 * count) + _up(12 * count)
		rows = [[struct.unpack_from("<4f", data, here + j * stride + 16 * i) for i in range(count)] for j in range(len(bones))]
		normals = [[struct.unpack_from("<3f", data, here + j * stride + _up(16 * count) + 12 * i) for i in range(count)] for j in range(len(bones))]
		end = here + len(bones) * stride
		uv = [struct.unpack_from("<2f", data, end + 8 * i) for i in range(count)] if form & 0x100 else [(0.0, 0.0)] * count
		return Skin(rp.name_of(data[at:end]), end - at, kind, bones, [[r[:3] for r in one] for one in rows], [[r[3] for r in one] for one in rows], normals, uv, triangles,
			texture_of.get(material, NO_TEXTURE) if form & 0x100 else NO_TEXTURE, TWO_SIDED if notes & 0x4000 else 0)
	stride = _up(12 * count)
	places, normals = ([struct.unpack_from("<3f", data, here + k * stride + 12 * i) for i in range(count)] for k in (0, 1))
	uv = [struct.unpack_from("<2f", data, here + 2 * stride * shapes + 8 * i) for i in range(count)] if form & 0x100 else [(0.0, 0.0)] * count
	end = here + 2 * stride
	moves = [tuple([struct.unpack_from("<3f", data, here + (2 * n + k) * stride + 12 * i) for i in range(count)] for k in (0, 1)) for n in range(1, shapes)]
	return Skin(rp.name_of(data[at:end]), end - at, kind, (node,), [places], [[1.0] * count], [normals], uv, triangles, texture_of.get(material, NO_TEXTURE) if form & 0x100 else NO_TEXTURE,
		(TWO_SIDED if notes & 0x4000 else 0) | (SECOND_TEXTURE if notes & 0x1000 else 0), moves)


def meshes_of(data: bytes, at: int) -> List[Tuple[int, int]]:
	"""Where the ready-made meshes of a record 1 or 3 lie, and how many 16 bytes they are. A record 3 has a table for each of its parts, whose first row is the resting shape
	(port/overrides/dds1/sdfModelLinkShapedDrawPacket.c)."""
	_, packed, packet, _ = struct.unpack_from("<4I", data, at)
	if data[at] != 3:
		return [(packet, packed & 0xFFFF)]
	parts = packet & 0xFFFF
	if not parts:
		raise PeopleError("a ready-made face without parts")
	return [struct.unpack_from("<IH", data, table) for table in struct.unpack_from(f"<{parts}I", data, at + 12)]


def moves_of(data: bytes, at: int, part: int) -> List[tuple]:
	"""The other shapes of one part of the record 3 at at: the later rows of its table, each a mesh with only a head, places and normals. How many rows there are is in the record (word 2's high half)."""
	parts, rows = struct.unpack_from("<2H", data, at + 8)
	table = struct.unpack_from(f"<{parts}I", data, at + 12)[part]
	moves = []
	for n in range(1, rows):
		packet, quads = struct.unpack_from("<IH", data, table + 8 * n)
		head, places, count = *struct.unpack_from("<I8xI", data, packet), data[packet + 14]   # the vector chip's words: one row of 4 x 16 bit, then rows of 3 x 32 bit
		count = count or 256
		if head != 0x6D01C000 or places != 0x6800C001 | (count & 255) << 16 or struct.unpack_from("<I", data, packet + 16 + 12 * count)[0] != 0x6800C001 + count | (count & 255) << 16 or 20 + 24 * count > quads * 16:
			raise PeopleError("a face whose other shapes are of another form")
		moves.append(tuple([struct.unpack_from("<3f", data, packet + 16 + k * (12 * count + 4) + 12 * i) for i in range(count)] for k in (0, 1)))
	return moves


def read_mesh(data: bytes, at: int, mesh: Tuple[int, int], node: int, asset: fld.ModelAsset, texture: int):
	"""One mesh (meshes_of) of the record 1 or 3 at at, made ready for the vector chip. With normals it is a stiff part of a person, else a thing."""
	kind, material, (packet, quads) = data[at], struct.unpack_from("<H", data, at + 6)[0], mesh
	draw = fld.ModelDraw(at, material, quads, packet)
	piece = rp.read_piece(data, draw, asset)
	if not piece.flags & rp.HAS_NORMALS:
		return piece
	places, normals, uv, triangles, flags = [], [], [], [], 0
	for m in fld.read_meshes(data, packet, draw.quadwords * 16):
		on = m.texcoords or [(0.0, 0.0)] * len(m.positions)   # without a texture: only the material's colour (pc011.PB)
		if len(m.normals) != len(m.positions) or len(on) != len(m.positions):
			raise PeopleError("a stiff part of another form")
		triangles += [tuple(len(places) + i for i in t[:3]) for t in m.triangles]
		places += [tuple(p[:3]) for p in m.positions]
		normals += [tuple(n[:3]) for n in m.normals]
		uv += [tuple(u) for u in on]
		texture = texture if m.texcoords else NO_TEXTURE
		flags |= TWO_SIDED if m.controls[0] & 0x4000 else 0
	return Skin(piece.name, piece.bytes, kind, (node,), [places], [[1.0] * len(places)], [normals], uv, triangles, texture, flags)


def keep(skins: Dict[int, Skin], s: Skin) -> None:
	"""One more piece of a person. The same mesh may hang on a second bone (fingers): a stiff one is in the bone's own space, so one piece serves both, and the PSP takes the bone the game gives it."""
	old = skins.setdefault(s.name, s)
	if old.triangles != s.triangles or old.places != s.places or (old.bones != s.bones and (len(s.bones) > 1 or len(old.bones) > 1)):
		raise PeopleError(f"two pieces with the name {s.name:08x}")


def read_person(path: Path) -> Person:
	return person_of(Path(path).read_bytes(), path)


def person_of(whole: bytes, path: object) -> Person:
	"""whole: a model file. path: only for the words of an error."""
	try:
		parts = packets(whole)
		if "MD00" not in parts or "TXP0" not in parts:
			raise PeopleError("no model in it")
		table = struct.unpack_from("<I", parts["MD00"])[0]
		data = parts["MD00"][16:]
		root = struct.unpack_from("<2I", data)
		items = fld.read_items(data, root[0], table)
		texture_of = {}
		assets = fld.read_assets(data, root[1], table)
		for a in assets:
			fields = dict(a.fields)
			if "resource_04" in fields:
				texture_of[a.index] = int(fields["resource_04"][0])
		skins: Dict[int, Skin] = {}
		things: Dict[int, rp.Piece] = {}
		uses: List[Use] = []
		for it in items:
			lists = it.commands
			while lists and (one := struct.unpack_from("<I", data, lists)[0]):
				lists += 4
				count, level = struct.unpack_from("<2H", data, one)
				for k in range(count):
					at = struct.unpack_from("<I", data, one + 4 + 4 * k)[0]
					kind, material = data[at], struct.unpack_from("<H", data, at + 6)[0]   # word 1's high half, in a ready-made one and in the others (read_mesh, read_skin)
					if kind in (7, 8):
						found = [read_skin(data, at, texture_of)]
					elif kind == 2:
						found = [read_ready_skin(data, at, texture_of)]
					elif kind in (4, 5):
						found = [read_shaped(data, at, it.node_id, texture_of)]
					elif kind in (1, 3):
						found = [read_mesh(data, at, m, it.node_id, assets[material], texture_of.get(material, NO_TEXTURE)) for m in meshes_of(data, at)]
						if kind == 3:
							found = [s._replace(moves=moves_of(data, at, k)) if isinstance(s, Skin) else s for k, s in enumerate(found)]
					else:
						raise PeopleError(f"a piece of kind {kind}")   # 6: none seen
					for s in found:
						if isinstance(s, rp.Piece):
							if things.setdefault(s.name, s) != s:
								raise PeopleError(f"two things with the name {s.name:08x}")
							continue
						s = s if s.bones else s._replace(bones=(it.node_id,))
						uses.append(Use(level, material, s.name, at))
						keep(skins, s)
		return Person(list(skins.values()), resting(items), read_textures(parts["TXP0"]), list(things.values()), uses)
	except (fld.FldError, tmx.TmxError, rp.RoomError, struct.error, IndexError, MemoryError) as e:
		raise PeopleError(f"{path}: {e}") from e


# ---- one place for all bones ----
def solve_bones(who: Person) -> Dict[int, Map]:
	"""The pose the skin was made in, which has to fit: see _pose."""
	maps, off = _pose(who, 1)
	if off > MOST_OFF:
		raise PeopleError(f"no pose fits this skin: a corner's bones are {off:.3f} apart")
	return _not_squashed(who, maps)


def near_pose(who: Person) -> Tuple[Dict[int, Map], float]:
	"""As solve_bones, but for a skin that was changed after it was made: the pose that is the least off, and how far that is. Where a bone would be squashed to make a few flat corners fit, the
	resting pose holds firmer."""
	try:
		return solve_bones(who), 0.0
	except PeopleError as e:
		why = e
	best = None
	for firmer in FIRMER:
		try:
			maps, off = _pose(who, firmer)
			if off <= NEARLY and (best is None or off < best[1]):
				best = _not_squashed(who, maps), off
		except PeopleError:
			pass
	if best is None:
		raise why
	return best


def loosened(who: Person) -> Tuple[Person, Dict[int, Map], float, int]:
	"""For a skin that no pose fits, not even nearly: the corners whose bones do not agree follow their heaviest bone alone, the worst first, until the rest fits. A joint opens or folds a little
	there, which is better than a person who is not there. The person as it is then drawn, the pose, how far the rest is off and how many corners were taken off their other bones."""
	weights = {s.name: np.array(s.weights) for s in who.skins}
	first, all_corners = {n: w.copy() for n, w in weights.items()}, sum(len(s.uv) for s in who.skins)

	def alone(name: int, v: int) -> None:
		w = weights[name][:, v]
		heaviest = int(first[name][:, v].argmax())
		w[:] = 0
		w[heaviest] = 1

	for _ in range(LOOSER):
		now = who._replace(skins=[s._replace(weights=weights[s.name].tolist()) for s in who.skins])
		cut = sum(int((weights[n] != first[n]).any(0).sum()) for n in weights)
		if cut > MOST_LOOSE * all_corners:
			break
		for firmer in FIRMER:
			maps, off = _pose(now, firmer)
			bad = _squashed(who, maps)
			if off <= NEARLY and not bad:
				return now, maps, off, cut
		# the last pose is the firmest: a loose one flattens the whole person to please a few corners, and hides which ones they are
		apart = {}
		for s in now.skins:   # how far each corner's bones have it apart
			at = np.array([np.array(p) @ maps[b][:3] + maps[b][3] for p, b in zip(s.places, s.bones)])
			on = weights[s.name] > 0
			low, high = np.where(on[..., None], at, np.inf).min(0), np.where(on[..., None], at, -np.inf).max(0)
			apart[s.name] = np.where(on.sum(0) > 1, (high - low).max(1), 0)
		if off > NEARLY:
			limit = max(NEARLY, off / 2)   # a few that are far off pull the good ones along: only the worst go in one turn
			for name, a in apart.items():
				for v in np.nonzero(a > limit)[0]:
					alone(name, v)
		else:   # all is near, but a bone is squashed all the same: that one shares no corner any more
			for s in now.skins:
				for j in [j for j, b in enumerate(s.bones) if b in bad]:
					for v in np.nonzero((weights[s.name][j] > 0) & ((weights[s.name] > 0).sum(0) > 1))[0]:
						alone(s.name, v)
	raise PeopleError("no pose fits this skin, also without its worst corners")


def _squashed(who: Person, maps: Dict[int, Map]) -> Dict[int, float]:
	"""the bones that would grow or shrink too much, and how many times"""
	with np.errstate(divide="ignore", invalid="ignore"):   # a bone that is flat at rest gives no number, and no number is not between the two either
		grown = {b: abs(np.linalg.det(m[:3]) / np.linalg.det(who.rest.get(b, np.eye(4, 3))[:3])) for b, m in maps.items()}
	return {b: g for b, g in grown.items() if not .5 < g < 2}


def _not_squashed(who: Person, maps: Dict[int, Map]) -> Dict[int, Map]:
	for b, grown in _squashed(who, maps).items():
		raise PeopleError(f"no pose fits this skin: bone {b} would grow {grown:.3g} times")
	return maps


def _pose(who: Person, firmer: float) -> Tuple[Dict[int, Map], float]:
	"""The pose the skin was made in: one map a bone, so that a corner's places in its bones' spaces fall together. The resting pose is nearly it (an artist moved or stretched some bones later);
	it holds what the shared corners leave open. In each group of bones that share corners, the one with the most stays exactly at rest: without that, making everything smaller also brings the
	places together."""
	rows, bones = [], {}
	for s in who.skins:
		for b in s.bones:
			bones.setdefault(b, len(bones))
		for v in range(len(s.uv)):
			mine = [j for j in range(len(s.bones)) if s.weights[j][v] > 0]
			rows += [(bones[s.bones[a]], s.places[a][v], bones[s.bones[b]], s.places[b][v]) for a, b in zip(mine, mine[1:])]
	first = np.array([who.rest.get(b, np.eye(4, 3)) for b in bones]).reshape(-1, 3)
	group = list(range(len(bones)))

	def head(k: int) -> int:
		while group[k] != k:
			k = group[k]
		return k
	for a, _, b, _ in rows:
		group[head(a)] = head(b)
	shared = collections.Counter(k for a, _, b, _ in rows for k in (a, b))
	fast = {}
	for k in range(len(bones)):
		if head(k) not in fast or shared[k] > shared[fast[head(k)]]:
			fast[head(k)] = k
	# a bone may rather move than turn or stretch: the few corners a fingertip shares lie flat, and leave its length open
	hold = np.array([[1e3] * 4 if k in fast.values() else [3e-2] * 3 + [1e-3] for k in range(len(bones))]).ravel()
	left, right = np.zeros((len(rows) + len(first), len(first))), np.zeros((len(rows) + len(first), 3))
	for i, (a, p, b, q) in enumerate(rows):
		left[i, 4 * a:4 * a + 4] += (*p, 1)
		left[i, 4 * b:4 * b + 4] -= (*q, 1)
	hold *= firmer
	left[len(rows):] = np.diag(hold)
	right[len(rows):] = first * hold[:, None]
	found = np.linalg.lstsq(left, right, rcond=None)[0]
	off = np.abs(left[:len(rows)] @ found).max() if rows else 0.0
	return {b: found[4 * k:4 * k + 4] for b, k in bones.items()}, float(off)


def _undo(m: Map) -> Map:
	back = np.linalg.inv(m[:3])
	return np.vstack([back, -m[3] @ back])


def _whole(weights: Sequence[float]) -> List[int]:
	"""Weights as whole numbers of 128 whose sum is 128."""
	total = sum(weights)
	exact = [w / total * 128 for w in weights]
	out = [int(w) for w in exact]
	for j in sorted(range(len(out)), key=lambda j: out[j] - exact[j])[:128 - sum(out)]:
		out[j] += 1
	return out


def faces_of(who: Person) -> Dict[int, List[Use]]:
	"""The records that are a face of their own: with other shapes, all their parts alike and nowhere else in the lists. Not in the lighter level of detail: that is for people far away."""
	by_name, records, times = {s.name: s for s in who.skins}, collections.defaultdict(list), collections.Counter((u.level, u.name) for u in who.uses)
	for u in who.uses:
		records[u.record].append(u)
	def alike(uses: List[Use]) -> bool:
		skins = [by_name[u.name] for u in uses]
		return len({(u.level, u.material, s.texture, s.flags, s.bones, len(s.moves)) for u, s in zip(uses, skins)}) == 1 and all(times[u.level, u.name] == 1 for u in uses) and all(
			len(m) == len(s.uv) for s in skins for move in s.moves for m in move)
	return {record: uses for record, uses in records.items() if uses[0].level < 16 and by_name[uses[0].name].moves and alike(uses)}


def sew(who: Person, most: int = USUAL_BONES) -> List[Sewn]:
	"""Which pieces become one mesh: those of one list, material, texture and sidedness, as long as their bones fit. The piece with the most bones begins; the one that adds the fewest comes next.
	Each face that can move is a mesh of its own."""
	by_name, groups = {s.name: s for s in who.skins}, collections.defaultdict(dict)
	moving = faces_of(who)
	for u in who.uses:
		s = by_name[u.name]
		if u.record not in moving:
			groups[u.level, u.material, s.texture, s.flags, s.tint][s.name] = s   # one piece in two places of a list: drawn once
	out = [Sewn(uses[0].level, uses[0].material, by_name[uses[0].name].bones, [by_name[u.name] for u in uses], True) for uses in moving.values()]
	for (level, material, *_), members in sorted(groups.items()):
		left = sorted(members.values(), key=lambda s: (-len(s.bones), -len(s.triangles), s.name))
		while left:
			mine = [left.pop(0)]
			bones = set(mine[0].bones)
			while fits := [s for s in left if len(bones | set(s.bones)) <= most]:
				s = min(fits, key=lambda s: (len(bones | set(s.bones)), left.index(s)))
				left.remove(s)
				mine.append(s)
				bones |= set(s.bones)
			out.append(Sewn(level, material, tuple(sorted(bones)), mine))
	return out


def write_pack(path: Path, who: Person, most: int = USUAL_BONES, nearly: bool = False) -> dict:
	"""nearly: a skin that fits its pose only nearly is taken too, and told (near_pose)."""
	path = Path(path).resolve()
	if ROOT in path.parents:
		raise PeopleError(f"{path} is inside the repo: game data is never written there")
	if len(who.textures) > MOST_TEXTURES:
		raise PeopleError(f"{len(who.textures)} pictures, the PSP takes {MOST_TEXTURES} at most")
	if not who.skins and not any(t.shared for t in who.textures):   # a file with only shared textures is of use to the others
		raise PeopleError("no skinned piece and no shared texture in it")
	maps, off, cut = {}, 0.0, 0
	if who.skins and nearly:
		try:
			maps, off = near_pose(who)
		except PeopleError:
			who, maps, off, cut = loosened(who)
	elif who.skins:
		maps = solve_bones(who)
	spots, turned = {}, {}
	for s in who.skins:
		w = np.array(s.weights)
		spots[s.name] = sum(w[j][:, None] * (np.array(s.places[j]) @ maps[b][:3] + maps[b][3]) for j, b in enumerate(s.bones)) / w.sum(0)[:, None]
		turned[s.name] = sum(w[j][:, None] * (np.array(s.normals[j]) @ maps[b][:3]) for j, b in enumerate(s.bones))
	every = np.concatenate(list(spots.values())) if spots else np.zeros((1, 3))
	joined = sew(who, most)
	for s in (s for g in joined if g.face for s in g.pieces):   # the numbers must reach as far as a face does
		every = np.concatenate([every, *(spots[s.name] + np.array(places) @ maps[s.bones[0]][:3] for places, _ in s.moves)])
	low, high = every.min(0), every.max(0)
	scale = rp.f32(max(float((high - low).max()), 1e-3) / 65532 * 32768)   # the same for all three: the chip puts normals through the same matrix
	shift = [rp.f32(v) for v in (low + high) / 2]
	us, u_scale, u_shift = rp.squeeze([u[0] for s in who.skins for u in s.uv] or [0.0], False)
	vs, v_scale, v_shift = rp.squeeze([u[1] for s in who.skins for u in s.uv] or [0.0], False)
	texture_at = dict(zip((s.name for s in who.skins), np.cumsum([0] + [len(s.uv) for s in who.skins]).tolist()))
	row_of, bone_rows = {}, []
	for b, m in maps.items():
		back = _undo(m)
		row_of[b] = len(bone_rows)
		bone_rows.append(BONE.pack(b, *(scale * back[:3]).ravel(), *(np.array(shift) @ back[:3] + back[3])))
	def mesh(pieces: Sequence[Skin], bones: Sequence[int], corners: bytearray, numbers: list, sources: Optional[list] = None) -> tuple:
		"""these pieces behind what is in the two tables: the six words both kinds of row have. sources: this is a face, and its table goes there"""
		seen: Dict[tuple, int] = {}
		triangles = []
		for s in pieces:
			places = np.rint((spots[s.name] - shift) / scale * 32768).astype(int).tolist()
			mine, begun, own = [], len(seen), []
			for v in range(len(s.uv)):
				n = turned[s.name][v]
				n = np.rint(n / max(float(np.linalg.norm(n)), 1e-9) * 127).astype(int).tolist()
				parts = dict(zip(s.bones, _whole([s.weights[j][v] for j in range(len(s.bones))])))
				w = bytes(parts.get(b, 0) for b in bones) if len(bones) > 1 else b""
				at = texture_at[s.name] + v
				same = tuple(m[v] for move in s.moves for m in move) if sources is not None else ()   # two corners in one place may part when the face moves
				mine.append(seen.setdefault((w + bytes(len(w) & 1) + struct.pack("<2H3bx3h", us[at], vs[at], *n, *places[v]), same), len(seen)))
				if mine[-1] == begun + len(own):
					own.append(v)
			if sources is not None:
				sources += [len(s.uv), len(own), *own]
			triangles += [t for t in (tuple(mine[i] for i in t) for t in s.triangles) if len(set(t)) == 3]
		loose, strip = [i for t in triangles for i in t], rp.joined_strip(triangles)
		flags = pieces[0].flags | (STRIP if len(strip) < len(loose) else 0) | (TINTED if pieces[0].tint else 0)
		order = strip if flags & STRIP else loose
		row = (len(corners), len(seen), len(numbers), len(order), pieces[0].texture, flags)
		corners += b"".join(corner for corner, _ in seen)
		corners += bytes(-len(corners) % 4)
		numbers += order
		return row

	colour = lambda s: int.from_bytes(bytes(s.tint), "little")  # noqa: E731
	piece_rows, corners, numbers, place_of = [], bytearray(), [], {}
	for s in sorted(who.skins, key=lambda s: s.name):
		if s.texture != NO_TEXTURE and s.texture >= len(who.textures):
			raise PeopleError(f"piece {s.name:08x} wants texture {s.texture}, there are {len(who.textures)}")
		place_of[s.name] = len(piece_rows)
		piece_rows.append(PIECE.pack(s.name, s.bytes, *mesh([s], s.bones, corners, numbers), *([row_of[b] for b in s.bones] + [0] * 4)[:4], len(s.bones), 0, colour(s)))
	sewn_rows, members, sewn_corners, sewn_numbers, face_rows, sources = [], [], bytearray(), [], [], []
	for g in joined:
		if g.face:   # a step in the bone's space, as a row times this, is one of the pack's; a normal's length 1 is 127
			face_rows.append(FACE.pack(len(sewn_rows), len(g.pieces), len(sources), *(maps[g.bones[0]][:3] / scale * 32768).ravel(), scale / 32768 * 127))
		sewn_rows.append(SEWN.pack(*mesh(g.pieces, g.bones, sewn_corners, sewn_numbers, sources if g.face else None), *([row_of[b] for b in g.bones] + [0] * 8)[:8], len(g.bones), g.level, g.material, len(g.pieces), len(members), colour(g.pieces[0])))
		members += [place_of[s.name] for s in g.pieces]
	texture_rows, blobs = [], []
	tables = [b"".join(piece_rows), b"".join(bone_rows), bytes(corners), struct.pack(f"<{len(numbers)}H", *numbers), bytes(TEXTURE.size * len(who.textures)),
		b"".join(sewn_rows), struct.pack(f"<{len(members)}H", *members), bytes(sewn_corners), struct.pack(f"<{len(sewn_numbers)}H", *sewn_numbers), b"".join(face_rows), struct.pack(f"<{len(sources)}H", *sources)]
	at, starts = HEADER.size, []
	for t in tables:
		starts.append(at)
		at = _up(at + len(t), 64)
	for t in who.textures:
		if not t.rgba:
			texture_rows.append(TEXTURE.pack(t.width, t.height, 0, 0, 0, 0, t.shared, 0))
			continue
		bits, dots, palette = rp.texture_bytes(t.width, t.height, t.rgba)
		texture_rows.append(TEXTURE.pack(t.width, t.height, bits, rp.see_through(t.rgba), at, _up(at + len(palette), 64), t.shared, 0))
		for part in (palette, dots):
			blobs.append((at, part))
			at = _up(at + len(part), 64)
	tables[4] = b"".join(texture_rows)
	out = bytearray(at)
	head = HEADER.pack(MAGIC, at, len(piece_rows), len(bone_rows), len(corners), len(numbers), len(texture_rows), *starts[:5], u_scale, v_scale, u_shift, v_shift,
		len(sewn_rows), starts[5], len(members), starts[6], len(sewn_corners), starts[7], len(sewn_numbers), starts[8], len(face_rows), starts[9] if face_rows else 0, len(sources), starts[10] if face_rows else 0)
	for where, part in [(0, head), *zip(starts, tables), *blobs]:
		out[where:where + len(part)] = part
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_bytes(out)
	return {"pieces": len(piece_rows), "bones": len(bone_rows), "corners": sum(p[3] for p in map(PIECE.unpack, piece_rows)), "triangles": sum(len(s.triangles) for s in who.skins), "corner numbers": len(numbers),
		"textures": len(texture_rows), **({"ONE COLOUR where the corners differ": sum(s.uneven > 0 for s in who.skins)} if any(s.uneven for s in who.skins) else {}), "sewn meshes": len(sewn_rows), "sewn corners": sum(r[1] for r in map(SEWN.unpack, sewn_rows)), "sewn corner numbers": len(sewn_numbers), "bytes": at, **({"faces that move": len(face_rows)} if face_rows else {}), **({"hundredths a corner is off": round(off * 100)} if off else {}),
		**({"corners that follow one bone": cut} if cut else {})}


# ---- for the tests: the pack as it stands in the file ----
class PackPiece(NamedTuple):
	name: int
	bytes: int
	corners: List[tuple]      # (weights, (u, v), normal, place), the pack's own numbers
	numbers: tuple
	texture: int
	flags: int
	bones: tuple
	tint: tuple = ()

	def numbered(self) -> List[tuple]:
		"""the triangles as three corner numbers each, the strip's flat joints left out"""
		n = self.numbers
		if not self.flags & STRIP:
			return [n[k:k + 3] for k in range(0, len(n), 3)]
		return [t for t in ((n[k], n[k + 1], n[k + 2]) if k % 2 == 0 else (n[k + 1], n[k], n[k + 2]) for k in range(len(n) - 2)) if len(set(t)) == 3]


class PackSewn(NamedTuple):
	piece: PackPiece          # as if it was one; name and bytes 0
	level: int
	material: int
	members: tuple


class PackFace(NamedTuple):
	sewn: int
	turn: np.ndarray
	normal: float
	parts: List[tuple]        # (corners of the part in the game's record, which of them the mesh's next corners are)


class PackFile(NamedTuple):
	pieces: List[PackPiece]
	maps: List[np.ndarray]
	bones: List[int]
	textures: List[tuple]
	uv_scale: tuple
	uv_shift: tuple
	sewn: List[PackSewn]
	faces: List[PackFace] = []


def read_pack(data: bytes) -> PackFile:
	if len(data) < HEADER.size or data[:8] != MAGIC:
		raise PeopleError("no pack of a person")
	_, size, pieces, bones, corner_bytes, numbers, textures, at_pieces, at_bones, at_corners, at_numbers, at_textures, *uv = HEADER.unpack_from(data)
	uv, (sewn, at_sewn, members, at_members, _, at_sewn_corners, _, at_sewn_numbers, faces, at_faces, _, at_sources) = uv[:4], uv[4:]
	if size != len(data) or at_corners + corner_bytes > at_numbers or at_numbers + 2 * numbers > at_textures or at_textures + TEXTURE.size * textures > size:
		raise PeopleError("a broken pack")
	def mesh(name, size, row, bones, at_corners, at_numbers, tint):
		n = len(bones)
		form = struct.Struct(f"<{n}B{n & 1}x2H3bx3h" if n > 1 else "<2H3bx3h")
		at = [form.unpack_from(data, at_corners + row[0] + form.size * k) for k in range(row[1])]
		w = n if n > 1 else 0
		return PackPiece(name, size, [(c[:w] or (128,), c[w:w + 2], c[w + 2:w + 5], c[w + 5:]) for c in at], struct.unpack_from(f"<{row[3]}H", data, at_numbers + 2 * row[2]), row[4], row[5], bones, tuple(tint.to_bytes(4, "little")) if row[5] & TINTED else ())

	out, joined = [], []
	for i in range(pieces):
		r = PIECE.unpack_from(data, at_pieces + PIECE.size * i)
		out.append(mesh(r[0], r[1], r[2:8], r[8:8 + r[12]], at_corners, at_numbers, r[14]))
	for i in range(sewn):
		r = SEWN.unpack_from(data, at_sewn + SEWN.size * i)
		joined.append(PackSewn(mesh(0, 0, r[:6], r[6:6 + r[14]], at_sewn_corners, at_sewn_numbers, r[19]), r[15], r[16], struct.unpack_from(f"<{r[17]}H", data, at_members + 2 * r[18])))
	moving = []
	for i in range(faces):
		mesh_number, count, first, *turn = FACE.unpack_from(data, at_faces + FACE.size * i)
		at, parts = at_sources + 2 * first, []
		for _ in range(count):
			all_of_it, used = struct.unpack_from("<2H", data, at)
			parts.append((all_of_it, struct.unpack_from(f"<{used}H", data, at + 4)))
			at += 4 + 2 * used
		moving.append(PackFace(mesh_number, np.array(turn[:9]).reshape(3, 3), turn[9], parts))
	rows = [BONE.unpack_from(data, at_bones + BONE.size * i) for i in range(bones)]
	return PackFile(out, [np.array(r[1:]).reshape(4, 3) for r in rows], [r[0] for r in rows], [TEXTURE.unpack_from(data, at_textures + TEXTURE.size * i) for i in range(textures)], tuple(uv[:2]), tuple(uv[2:]), joined, moving)


def write_things(path: Path, who: Person) -> dict:
	"""As a room's pack. A thing with a texture of another file is refused: none is known."""
	if any(p.texture != NO_TEXTURE and (p.texture >= len(who.textures) or not who.textures[p.texture].rgba) for p in who.things):
		raise PeopleError("a thing whose texture is not in its file")
	blank = (8, 8, bytes(256))   # a stand-in: its number must stay taken
	return rp.write_pack(path, rp.Room(who.things, [(t.width, t.height, t.rgba) if t.rgba else blank for t in who.textures]))


def make(person: Path, folder: Path, bones: int = USUAL_BONES) -> List[Tuple[str, dict]]:
	"""All packs of one file: their names and what is in them."""
	return make_packs(read_person(person), person.stem, folder, bones, nearly=True)


def make_packs(who: Person, name: str, folder: Path, bones: int, nearly: bool = False) -> List[Tuple[str, dict]]:
	made = []
	if who.skins or any(t.shared and t.rgba for t in who.textures):
		made.append((name + ".body", write_pack(folder / (name + ".body"), who, bones, nearly)))
	if who.things:
		made.append((name + ".room", write_things(folder / (name + ".room"), who)))
	if not made:
		raise PeopleError(f"{name}: nothing to draw in it")
	return made


def main(argv: Optional[Sequence[str]] = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("person", type=Path)
	ap.add_argument("folder", type=Path)
	ap.add_argument("--bones", type=int, default=USUAL_BONES, choices=range(4, MOST_BONES + 1), help="at most so many in one sewn mesh (a piece alone has up to 4)")
	a = ap.parse_args(argv)
	try:
		made = make(a.person, a.folder, a.bones)
	except (PeopleError, rp.RoomError, OSError) as e:
		print(f"FAILED: {e}", file=sys.stderr)
		return 1
	for name, counts in made:
		print(f"{name}: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
	return 0


if __name__ == "__main__":
	sys.exit(main())
