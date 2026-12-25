#!/usr/bin/env python3
"""Turns one room file of the game (an .LB archive with its models and textures) into a pack the PSP's graphics chip can read as it is (kb/adr/0004).

  python tools/room_pack.py <room>.LB <out>.room        the pack holds game data: it never goes into the repo, and this tool refuses to put it there

The game's files are read by tools/game_files.py. All numbers are little-endian.

  header   "DDSROOM1", then 32-bit numbers: file bytes, pieces, boxes, corners, textures, where each of the four tables begins, and how many small versions a texture has at most
  piece    64 bytes, in the order of its name: name, bytes of the game's mesh, first box, boxes, texture (0xFFFFFFFF: none), flags, then floats: scale 3, shift 3,
           uv scale 2, uv shift 2. A place is number / 32768 * scale + shift, a texture place the same
  box      20 bytes: lowest and highest place (6 x 16 bit), first corner (32 bit), corners (16 bit), triangles (16 bit). One joined strip each
  corner   16 bytes: texture place 2 x 16 bit, colour 4 x 8, place 3 x 16 bit signed, filling: the order the chip wants (PSPSDK pspgu.h, sceGuDrawArray)
  texture  16 bytes: width, height (16 bit), bits a dot (16 bit), filling, where its palette and its dots begin. The dots are rearranged for the chip ("swizzled").
           Behind them its small versions, each half as wide and half as high (how_many_small): far away the chip then reads neighbours, not a dot here and a dot there

NEW: no human-made example to follow, except the block order of the dots and the rule for the colours of the small versions (persona4-psp does the same on the PSP; its CHANGELOG, b808).
"""
from __future__ import annotations

import argparse
import collections
import struct
import sys
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import game_files  # noqa: E402

fld = lb = tmx = game_files   # models, archives and pictures: one reader, the names say which of its parts is meant

MAGIC = b"DDSROOM1"
HEADER = struct.Struct("<8s10I16x")
PIECE = struct.Struct("<6I10f")
BOX = struct.Struct("<6hIHH")
CORNER = struct.Struct("<2H4B3h2x")
TEXTURE = struct.Struct("<4H2I")
NO_TEXTURE = 0xFFFFFFFF
HAS_UV, HAS_COLOR, UV_IS_FOUR, HAS_NORMALS, SECOND_TEXTURE, SEE_THROUGH, NO_FOG = 1, 2, 4, 8, 16, 32, 64
GS_PRIM_FOG = 0x20       # bit 5 of the PS2 chip's PRIM register, which a mesh's third header number holds (tools/game_files.py ModelMesh.controls)
DOTS_UNDER, DOTS_BETWEEN = 1, 2   # what a texture has: dots that fail the game's test of list 0, and those of them that still show
LIST_0_LEAST = 0x60 * 2  # that test: 0x60 or more, in the PC build's recording (kb/game/psp-room-drawing.md); see-through values are doubled in the pack
SMALL = 4            # small versions of a texture at most, a port choice: a wall at the end of a corridor of save 3 wants the fourth (kb/game/psp-room-drawing.md)
BOX_TRIANGLES = 96   # a port choice: small enough that few boxes cross the picture's border, big enough that few boxes are asked
Triangle = Tuple[int, int, int]


class RoomError(ValueError):
	pass


class Piece(NamedTuple):
	name: int                 # name_of its bytes in the game's memory
	bytes: int
	corners: List[tuple]      # ((x, y, z), (u, v), (r, g, b, a))
	triangles: List[Triangle]
	texture: int
	flags: int


class Room(NamedTuple):
	pieces: List[Piece]
	textures: List[Tuple[int, int, bytes]]   # width, height, RGBA
	guessed: int = 0          # pieces that are drawn with another one's texture, see one_of_each
	changed: int = 0          # textures the chip could not use as they are, see fit
	odd: int = 0              # pieces of another kind, not in the pack, see only_ready_made


def name_of(data: bytes) -> int:
	"""FNV-1a over 32-bit words. The PSP does the same over the mesh in its memory (platform/psp/room_pack.h)."""
	h = 0x811C9DC5
	for (w,) in struct.iter_unpack("<I", data):
		h = (h ^ w) * 0x01000193 & 0xFFFFFFFF
		h ^= h >> 15                             # a multiplication only carries upwards: without this the high bits of a word would not reach the low ones
	return h


def joined_strip(triangles: Sequence[Triangle]) -> list:
	"""One strip that draws all the triangles, each with its own side in front. Flat triangles join the parts."""
	edge = collections.defaultdict(list)
	for t, (a, b, c) in enumerate(triangles):
		for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
			edge[x, y].append((t, z))
	used = [False] * len(triangles)

	def grow(t: int, first: Triangle) -> Tuple[list, List[int]]:
		strip, mine, seen = list(first), [t], {t}
		while True:
			a, b = strip[-2:]
			if len(strip) % 2:   # the next one is drawn the other way round
				a, b = b, a
			for n, z in edge[a, b]:
				if not used[n] and n not in seen and z not in (a, b):
					strip.append(z)
					mine.append(n)
					seen.add(n)
					break
			else:
				return strip, mine

	out: list = []
	for t, (a, b, c) in enumerate(triangles):
		if used[t]:
			continue
		strip, mine = max((grow(t, f) for f in ((a, b, c), (b, c, a), (c, a, b))), key=lambda g: len(g[1]))
		for n in mine:
			used[n] = True
		if out:
			out += [out[-1], strip[0]]
			if len(out) % 2:         # a part must begin at an even place, or its triangles turn their backs
				out.append(strip[0])
		out += strip
	return out


def boxes(triangles: Sequence[Triangle], places: Sequence[tuple], limit: int = BOX_TRIANGLES) -> List[List[Triangle]]:
	"""Neighbouring triangles together, at most so many: halved along the longest side until they fit."""
	if len(triangles) <= limit:
		return [list(triangles)] if triangles else []
	middle = [tuple(sum(places[i][k] for i in t) for k in range(3)) for t in triangles]
	axis = max(range(3), key=lambda k: max(m[k] for m in middle) - min(m[k] for m in middle))
	order = sorted(range(len(triangles)), key=lambda i: middle[i][axis])
	half = len(order) // 2
	return boxes([triangles[i] for i in order[:half]], places, limit) + boxes([triangles[i] for i in order[half:]], places, limit)


def f32(value: float) -> float:
	return struct.unpack("<f", struct.pack("<f", value))[0]


def squeeze(values: Sequence[float], signed: bool) -> Tuple[List[int], float, float]:
	"""Values as 16-bit numbers: value = number / 32768 * scale + shift."""
	low, high = min(values), max(values)
	if high - low <= max(abs(low), abs(high)) * 2 ** -20:   # flatter than the chip's own numbers can tell apart
		return [0] * len(values), 0.0, f32((low + high) / 2)
	bottom, top = (-32766, 32766) if signed else (1, 65533)   # a number free at both ends: scale and shift are rounded themselves
	scale = f32((high - low) / (top - bottom) * 32768)
	shift = f32(low - bottom / 32768 * scale)
	# Held at the ends: a thin piece far from the middle has a shift that a 32-bit float cannot hold exactly, and the loss is no bigger than that
	return [min(top + 1, max(bottom - 1, round((v - shift) / scale * 32768))) for v in values], scale, shift


def swizzle(data: bytes, line: int) -> bytes:
	"""Blocks of 16 bytes by 8 lines, one after the other: the order the chip reads fastest."""
	if line % 16 or len(data) % (line * 8):
		raise RoomError(f"a texture line of {line} bytes cannot be rearranged")
	return b"".join(data[(y + k) * line + x:(y + k) * line + x + 16] for y in range(0, len(data) // line, 8) for x in range(0, line, 16) for k in range(8))


def unswizzle(data: bytes, line: int) -> bytes:
	out, at = bytearray(len(data)), 0
	for y in range(0, len(data) // line, 8):
		for x in range(0, line, 16):
			for k in range(8):
				out[(y + k) * line + x:(y + k) * line + x + 16] = data[at:at + 16]
				at += 16
	return bytes(out)


def texture_bytes(width: int, height: int, rgba: bytes) -> Tuple[int, bytes, bytes]:
	"""(bits a dot, rearranged dots, palette). The game's textures have palettes, so nothing is lost. A few bring a small version of their own behind the whole one: left out, see small_ones."""
	rgba = rgba[:width * height * 4]
	if any(n & (n - 1) or not 8 <= n <= 512 for n in (width, height)):
		raise RoomError(f"the chip cannot use a texture of {width} x {height}")
	numbers: Dict[bytes, int] = {}
	dots = bytes(numbers.setdefault(rgba[i:i + 4], len(numbers)) if len(numbers) < 256 or rgba[i:i + 4] in numbers else _too_many() for i in range(0, len(rgba), 4))
	bits = 4 if len(numbers) <= 16 and width >= 32 else 8
	if bits == 4:
		dots = bytes(dots[i] | dots[i + 1] << 4 for i in range(0, len(dots), 2))
	return bits, swizzle(dots, width * bits // 8), b"".join(numbers).ljust(4 << bits, b"\0")


def how_many_small(width: int, height: int, bits: int, most: int) -> int:
	"""Each half as wide and half as high as the one before, as long as the chip's blocks of 16 bytes by 8 lines fit. platform/psp/room_pack.h pp_pack_small counts the same."""
	n = 0
	while n < most and (width >> n + 1) * bits // 8 >= 16 and height >> n + 1 >= 8:
		n += 1
	return n


def small_ones(width: int, height: int, rgba: bytes, most: int) -> List[bytes]:
	"""The small versions' rearranged dots, for the palette of texture_bytes. A dot stands for a square of the whole texture: the palette's colour nearest to its average, among those of its see-through
	value. A square with more than one such value keeps a dot of its corner: an average would close holes, or open them.
	NOT DONE: a few textures have a small version of the game's own (TMX, maxMipLevel in decomp/include/sdf.h) that is a different picture with its own rule for the distance. It is not used: these look near and
	far like the whole one."""
	rgba = rgba[:width * height * 4]
	bits, _, clut = texture_bytes(width, height, rgba)
	whole = np.frombuffer(rgba, np.uint8).reshape(height, width, 4).astype(np.int32)
	colors = np.array(list(dict.fromkeys(struct.unpack(f"<{width * height}I", rgba))), "<u4").view(np.uint8).reshape(-1, 4).astype(np.int32)   # in the palette's order, without its filling
	assert colors.astype(np.uint8).tobytes() == clut[:len(colors) * 4]
	out = []
	for level in range(1, how_many_small(width, height, bits, most) + 1):
		side, w, h = 1 << level, width >> level, height >> level
		squares = whole.reshape(h, side, w, side, 4).swapaxes(1, 2).reshape(h * w, side * side, 4)
		alpha, one = squares[:, 0, 3], (squares[:, :, 3] == squares[:, :1, 3]).all(1)
		wanted = np.where(one[:, None], squares[:, :, :3].mean(1), squares[:, 0, :3])
		far = ((wanted[:, None, :] - colors[None, :, :3]) ** 2).sum(2) + 1e9 * (alpha[:, None] != colors[None, :, 3])
		dots = far.argmin(1).astype(np.uint8)
		if bits == 4:
			dots = dots[0::2] | dots[1::2] << 4
		out.append(swizzle(dots.tobytes(), w * bits // 8))
	return out


def see_through(rgba: bytes) -> int:
	under = [a for a in set(rgba[3::4]) if a < LIST_0_LEAST]
	return (DOTS_UNDER if under else 0) | (DOTS_BETWEEN if any(under) else 0)


def _fewer_colours(rgba: np.ndarray, most: int = 256) -> np.ndarray:
	"""rows of 4 bytes, with at most so many different ones: the colours in groups, cut again and again where the dots differ most (median cut's idea), each group its average. Dots of different
	see-through values are never in one group while there are places for all, so the edges of holes stay sharp."""
	colors, where, count = np.unique(rgba, axis=0, return_inverse=True, return_counts=True)
	values = colors.astype(np.float64)
	alphas = np.unique(colors[:, 3])
	if len(alphas) > most // 4:   # a soft edge: only the three sorts of dots stay apart that see_through knows
		sort = (colors[:, 3] >= LIST_0_LEAST) * 1 + (colors[:, 3] > 0)
	else:
		sort = np.searchsorted(alphas, colors[:, 3])
	groups = [np.flatnonzero(sort == k) for k in np.unique(sort)]

	def spread(g: np.ndarray) -> Tuple[float, int]:   # how far its dots lie apart in all, and along which of the four
		far = ((values[g] - np.average(values[g], axis=0, weights=count[g])) ** 2 * count[g][:, None]).sum(0)
		return float(far.sum()), int(far.argmax())
	off = [spread(g) for g in groups]
	while len(groups) < most:
		k = max(range(len(groups)), key=lambda i: off[i][0])
		if off[k][0] <= 0:
			break
		g, axis = groups[k], off[k][1]
		low = values[g, axis] <= np.average(values[g, axis], weights=count[g])
		groups[k:k + 1] = [g[low], g[~low]]
		off[k:k + 1] = [spread(g[low]), spread(g[~low])]
	out = np.empty_like(colors)
	for g in groups:
		out[g] = np.rint(np.average(values[g], axis=0, weights=count[g])).astype(np.uint8)
	return out[where.ravel()]


def fit(texture: Tuple[int, int, bytes]) -> Tuple[int, int, bytes]:
	"""The texture as the chip can use it: 512 dots a side and 256 colours at most (texture_bytes). Most of the game's are so already and come back as they are. A few story scenes have photographs
	without a palette, up to 1024 x 1024: halved, and their colours put into 256 groups. Something is lost there, so write_pack counts them."""
	width, height, rgba = texture
	if max(width, height) <= 512 and len(set(struct.unpack(f"<{width * height}I", rgba))) <= 256:
		return texture
	dots = np.frombuffer(rgba, np.uint8).reshape(height, width, 4)
	while max(width, height) > 512:
		width, height = width // 2, height // 2
		squares = dots[:height * 2, :width * 2].reshape(height, 2, width, 2, 4).swapaxes(1, 2).reshape(height, width, 4, 4)
		dots = np.concatenate([np.rint(squares[..., :3].mean(2)).astype(np.uint8), squares[:, :, :1, 3]], 2)   # a corner's see-through value: an average would soften the edge of a hole
	return width, height, _fewer_colours(dots.reshape(-1, 4)).tobytes()


def textures_of(bundle: bytes) -> Tuple[tmx.Texture, ...]:
	"""As game_files.parse_bundle, but a texture may have a number for other files or a name: the 0x24 bytes behind its head, where that reader takes only zeros.
	One of 8 x 8 with a number is only a stand-in for another file's (tools/people_pack.py read_textures): still refused, none seen in a room."""
	clean = bytearray(bundle)
	base = 8 if bundle[8:12] == b"TXP0" else 0
	try:
		count = struct.unpack_from("<I", bundle, base + 8)[0] if bundle[base:base + 4] == b"TXP0" else 0
		for at in struct.unpack_from(f"<{count}I", bundle, base + 12) if base + 12 + 4 * count <= len(bundle) else ():
			at += base
			if bundle[at:at + 4] == b"TMX0" and at + 0x38 <= len(bundle) and struct.unpack_from("<2H", bundle, at + 10) != (8, 8):
				clean[at + 0x14:at + 0x38] = bytes(0x24)
				if clean[at + 0x12:at + 0x14] == bytes(2):   # "repeat both ways", as the PSP does with all of a room's textures
					clean[at + 0x12:at + 0x14] = b"\x00\xFF"
		return tmx.parse_bundle(bytes(clean))
	except struct.error as e:
		raise tmx.TmxError(f"textures that are cut off: {e}") from e


def _too_many() -> int:
	raise RoomError("a texture with more than 256 colours")


def read_piece(data: bytes, draw: fld.ModelDraw, asset: fld.ModelAsset) -> Piece:
	meshes = fld.read_meshes(data, draw.packet, draw.quadwords * 16)
	fields = dict(asset.fields)
	numbers: Dict[tuple, int] = {}
	triangles: List[Triangle] = []
	flags = SECOND_TEXTURE if "resource_20" in fields else 0
	for m in meshes:
		if not m.controls[0] & GS_PRIM_FOG:
			flags |= NO_FOG
		if m.texcoords:
			flags |= HAS_UV
		if m.attributes:
			flags |= UV_IS_FOUR
		if m.normals:
			flags |= HAS_NORMALS
		if m.colors:
			flags |= HAS_COLOR
			if any(c[3] < 0x80 for c in m.colors):
				flags |= SEE_THROUGH
		at = []
		for i, place in enumerate(m.positions):
			uv = m.texcoords[i] if m.texcoords else m.attributes[i][:2] if m.attributes else (0.0, 0.0)
			r, g, b, a = m.colors[i] if m.colors else (0x80,) * 4
			at.append(numbers.setdefault((place, uv, (r, g, b, min(2 * a, 255))), len(numbers)))   # the chip doubles the colours, not the see-through value (ADR 0004)
		triangles += [t for t in (tuple(at[i] for i in t[:3]) for t in m.triangles) if len(set(t)) == 3]
	return Piece(name_of(data[draw.packet:draw.packet + draw.quadwords * 16]), draw.quadwords * 16, list(numbers), triangles, int(fields["resource_04"][0]) if "resource_04" in fields else NO_TEXTURE, flags)


def one_of_each(pieces: Iterable[Piece], textures: Sequence[Tuple[int, int, bytes]]) -> Tuple[List[Piece], int]:
	"""One piece for each name, and how many of the others look different. The PSP finds a piece by its bytes in memory (platform/psp/room_draw.c find), so it cannot tell twins apart.
	NOT RIGHT: a room that has the same shape twice with two textures (a red lamp and a yellow one) gets the first one's texture on both. 9 pieces in 6 of the disc's 551 rooms."""
	kept: Dict[int, Piece] = {}
	guessed = 0
	for p in pieces:
		first = kept.setdefault(p.name, p)
		if first._replace(texture=p.texture) != p:
			raise RoomError(f"two pieces with the name {p.name:08x}")
		a, b = (None if n == NO_TEXTURE else textures[n] for n in (first.texture, p.texture))
		guessed += a != b
	return list(kept.values()), guessed


def read_room(path: Path) -> Room:
	try:
		parts = {e.extension: lb.entry_data(e) for e in lb.parse_archive(Path(path).read_bytes()).entries}
	except lb.LbError as e:
		raise RoomError(f"{path}: {e}") from e
	if "F1" not in parts or "TBN" not in parts:
		raise RoomError(f"{path}: no room in it")
	return room_of(parts["F1"], parts["TBN"], path)


def only_ready_made(data: bytes, items: Sequence[fld.ModelItem]) -> Tuple[bytes, int]:
	"""The model without the pieces that the main chip builds (first byte 7 or 8, as in people: 3 rooms, all of story scene 627), and how many those are: game_files.draws_of takes only 1. The lists
	become shorter, all else stays where it is."""
	out, odd, done = bytearray(data), set(), set()
	for it in items:
		at = it.commands
		while at and (one := struct.unpack_from("<I", data, at)[0]):
			at += 4
			if one in done:
				continue
			done.add(one)
			count, level = struct.unpack_from("<2H", data, one)
			draws = struct.unpack_from(f"<{count}I", data, one + 4)
			good = [d for d in draws if struct.unpack_from("<I", data, d)[0] == 1]
			odd |= set(draws) - set(good)
			struct.pack_into(f"<2H{len(good)}I", out, one, len(good), level, *good)
	return bytes(out), len(odd)


def room_of(data: bytes, bundle: bytes, path: object) -> Room:
	"""data: a room's F1 part. bundle: its TBN part, the textures. path: only for the words of an error."""
	try:
		pieces: List[Piece] = []
		odd = 0
		for items, assets in fld.room_models(data):
			plain, more = only_ready_made(data, items)
			odd += more
			pieces += [read_piece(data, draw, assets[draw.asset]) for draw in fld.draws_of(plain, items, len(assets))]
		textures = [(t.width, t.height, t.rgba[:t.width * t.height * 4]) for t in textures_of(bundle)]
		try:
			kept, guessed = one_of_each(pieces, textures)
		except RoomError as e:
			raise RoomError(f"{path}: {e}") from e
		fitting = [fit(t) for t in textures]
		return Room(kept, fitting, guessed, sum(a is not b for a, b in zip(textures, fitting)), odd)
	except (fld.FldError, tmx.TmxError, struct.error, IndexError) as e:
		raise RoomError(f"{path}: {e}") from e


def write_pack(path: Path, room: Room) -> dict:
	path = Path(path).resolve()
	if ROOT in path.parents:
		raise RoomError(f"{path} is inside the repo: game data is never written there")
	pieces, box_rows, corner_rows, count = [], [], [], 0
	for p in sorted(room.pieces, key=lambda p: p.name):
		if p.texture != NO_TEXTURE and p.texture >= len(room.textures):
			raise RoomError(f"piece {p.name:08x} wants texture {p.texture}, there are {len(room.textures)}")
		places = [squeeze([c[0][k] for c in p.corners], True) for k in range(3)]
		uvs = [squeeze([c[1][k] for c in p.corners], False) for k in range(2)]
		first = len(box_rows)
		for part in boxes(p.triangles, [c[0] for c in p.corners]):
			strip = joined_strip(part)
			at = [tuple(places[k][0][i] for k in range(3)) for i in strip]
			if len(strip) > 0xFFFF:
				raise RoomError("a box with too many corners")
			box_rows.append(BOX.pack(*(min(a[k] for a in at) for k in range(3)), *(max(a[k] for a in at) for k in range(3)), count, len(strip), len(part)))
			corner_rows += [CORNER.pack(uvs[0][0][i], uvs[1][0][i], *p.corners[i][2], *a) for i, a in zip(strip, at)]
			count += len(strip)
		pieces.append(PIECE.pack(p.name, p.bytes, first, len(box_rows) - first, p.texture, p.flags, *(x[1] for x in places), *(x[2] for x in places), *(x[1] for x in uvs), *(x[2] for x in uvs)))

	def up(n: int) -> int:   # to a line of the cache
		return (n + 63) & ~63
	at_pieces = up(HEADER.size)
	at_boxes = up(at_pieces + PIECE.size * len(pieces))
	at_corners = up(at_boxes + BOX.size * len(box_rows))
	at_textures = up(at_corners + CORNER.size * count)
	at = up(at_textures + TEXTURE.size * len(room.textures))
	rows, body = [], []
	for width, height, rgba in room.textures:
		bits, dots, palette = texture_bytes(width, height, rgba)
		dots += b"".join(small_ones(width, height, rgba, SMALL))
		rows.append(TEXTURE.pack(width, height, bits, see_through(rgba), at, up(at + len(palette))))
		for part in (palette, dots):
			body.append((at, part))
			at = up(at + len(part))
	out = bytearray(at)
	for where, part in [(0, HEADER.pack(MAGIC, at, len(pieces), len(box_rows), count, len(rows), at_pieces, at_boxes, at_corners, at_textures, SMALL)), (at_pieces, b"".join(pieces)), (at_boxes, b"".join(box_rows)),
			(at_corners, b"".join(corner_rows)), (at_textures, b"".join(rows)), *body]:
		out[where:where + len(part)] = part
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_bytes(out)
	return {"pieces": len(pieces), "boxes": len(box_rows), "triangles": sum(len(p.triangles) for p in room.pieces), "corners": count, "textures": len(rows), "bytes": at, **({"pieces with another one's texture": room.guessed} if room.guessed else {}),
		**({"textures made smaller or with fewer colours": room.changed} if room.changed else {}), **({"NOT MADE: pieces that the main chip builds": room.odd} if room.odd else {})}


class PackBox(NamedTuple):
	low: tuple
	high: tuple
	first: int
	count: int
	triangles: int


class PackPiece(NamedTuple):
	name: int
	bytes: int
	boxes: List[PackBox]
	texture: int
	flags: int
	scale: tuple
	shift: tuple
	uv_scale: tuple
	uv_shift: tuple


class PackFile(NamedTuple):
	pieces: List[PackPiece]
	corners: List[tuple]   # ((u, v), (r, g, b, a), (x, y, z)), the pack's own numbers
	textures: List[tuple]
	small: int            # small versions of a texture at most


def read_pack(data: bytes) -> PackFile:
	"""For the tests: the pack as it stands in the file."""
	if len(data) < HEADER.size:
		raise RoomError("no pack: too short")
	magic, size, pieces, box_count, corners, textures, at_pieces, at_boxes, at_corners, at_textures, small = HEADER.unpack_from(data)
	if magic != MAGIC or size != len(data) or at_textures + TEXTURE.size * textures > size or at_corners + CORNER.size * corners > at_textures:
		raise RoomError("no pack, or a broken one")
	rows = [BOX.unpack_from(data, at_boxes + BOX.size * i) for i in range(box_count)]
	all_boxes = [PackBox(r[0:3], r[3:6], *r[6:9]) for r in rows]
	out = []
	for i in range(pieces):
		r = PIECE.unpack_from(data, at_pieces + PIECE.size * i)
		out.append(PackPiece(r[0], r[1], all_boxes[r[2]:r[2] + r[3]], r[4], r[5], r[6:9], r[9:12], r[12:14], r[14:16]))
	all_corners = [CORNER.unpack_from(data, at_corners + CORNER.size * i) for i in range(corners)]
	return PackFile(out, [(c[0:2], c[2:6], c[6:9]) for c in all_corners], [TEXTURE.unpack_from(data, at_textures + TEXTURE.size * i) for i in range(textures)], small)


def main(argv: Optional[Sequence[str]] = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("room", type=Path)
	ap.add_argument("out", type=Path)
	a = ap.parse_args(argv)
	try:
		room = read_room(a.room)
		counts = write_pack(a.out, room)
	except (RoomError, OSError) as e:
		print(f"FAILED: {e}", file=sys.stderr)
		return 1
	flags = collections.Counter(p.flags for p in room.pieces)
	print(f"{a.out.name}: " + ", ".join(f"{v} {k}" for k, v in counts.items()) + f"; pieces by flags {dict(flags)}")
	return 0


if __name__ == "__main__":
	sys.exit(main())
