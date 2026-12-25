"""The game's files as the converters need them: archives (.LB), pictures (TXP0/TMX0) and models. Our own reader, so that it can go along to a tester, who has no decomp.

💡 Like a phrase book: only the words the converters use, not the whole language.

How the files look was found by the decomp (decomp/tools: lb.py, tmx.py, fld.py). The code here is ours, and tools/tests/test_game_files.py holds it against theirs, on every room and figure of the disc.
Not looked at here, theirs does: the list of pointers behind a room's data. All numbers are little-endian. A file that is not as expected gives FileError, never a guess.
"""
from __future__ import annotations

import struct
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np


class FileError(ValueError):
	pass


LbError = TmxError = FldError = FileError   # by the kind of file, as the converters call them


def _take(data: bytes, at: int, size: int, what: str) -> bytes:
	if at < 0 or size < 0 or at + size > len(data):
		raise FileError(f"{what} is cut off")
	return data[at:at + size]


def _numbers(form: str, data: bytes, at: int, what: str) -> tuple:
	return struct.unpack(form, _take(data, at, struct.calcsize(form), what))


# ---- archives ----
class Entry(NamedTuple):
	extension: str
	size: int          # when it is not pressed together
	pressed: bool
	stored: bytes


class Archive(NamedTuple):
	entries: Tuple[Entry, ...]


LAST = bytes.fromhex("ff00000010000000454e443000000000")   # the entry behind the last one: "END0"
BLOCK = 64                                                # each entry fills whole blocks


def unpress(data: bytes, size: int) -> bytes:
	"""An order is one byte: three bits what, five bits how many (0: two bytes follow with the number)."""
	out, at = bytearray(), 0

	def more(n: int) -> bytes:
		nonlocal at
		at += n
		return _take(data, at - n, n, "a pressed part")

	while len(out) < size:
		first = more(1)[0]
		what, count = first >> 5, first & 31 or int.from_bytes(more(2), "little")
		if first == 0xFF or not count or what > 5:
			raise FileError(f"no order for unpressing: {first:#x}")
		if what == 0:      # as it is
			out += more(count)
		elif what == 1:    # zeros
			out += bytes(count)
		elif what == 2:    # one byte, many times
			out += more(1) * count
		elif what == 5:    # each byte with a zero behind it
			pairs = bytearray(2 * count)
			pairs[::2] = more(count)
			out += pairs
		else:              # again what stood so far back, which may run into itself
			back = int.from_bytes(more(what - 2), "little")
			if not 0 < back <= len(out):
				raise FileError("a pressed part that looks back too far")
			piece = bytes(out[-back:])
			out += (piece * (count // back + 1))[:count]
	if len(out) != size or data[at:] != b"\xFF":
		raise FileError("a pressed part of another size")
	return bytes(out)


def parse_archive(data: bytes) -> Archive:
	out, at = [], 0
	while (head := _take(data, at, 16, "the head of an archive's entry"))[0] != 0xFF:
		_, pressed, _, size, name, raw = struct.unpack("<BBhI4sI", head)
		name = name.rstrip(b"\0")
		if pressed > 1 or size < 16 or not name or b"\0" in name or not name.isascii():
			raise FileError(f"no entry of an archive at {at:#x}")
		_take(data, at, -(-size // BLOCK) * BLOCK, "an archive's entry")
		entry = Entry(name.decode("ascii"), raw, bool(pressed), data[at + 16:at + size])
		if pressed:
			entry_data(entry)   # it must open
		elif raw not in (0, len(entry.stored)):
			raise FileError(f"an entry at {at:#x} with two sizes")
		out.append(entry)
		at += -(-size // BLOCK) * BLOCK
	if data[at:] != LAST.ljust(BLOCK, b"\0"):
		raise FileError("an archive without its end")
	return Archive(tuple(out))


def entry_data(entry: Entry) -> bytes:
	return unpress(entry.stored, entry.size) if entry.pressed else entry.stored


# ---- pictures ----
class Texture(NamedTuple):
	width: int
	height: int
	rgba: bytes


FOUR_BYTES, THREE_BYTES, TWO_BYTES, EIGHT_BITS, FOUR_BITS = 0x00, 0x01, 0x02, 0x13, 0x14   # the PS2 chip's names for a dot's form (PSMCT32, 24, 16, PSMT8, PSMT4)


def pixel_bytes(width: int, height: int, form: int, smaller: int, colours: int) -> int:
	"""Of a picture with its smaller versions and its list of colours, whose form is colours: FOUR_BYTES or TWO_BYTES."""
	dots = sum(max(1, width >> i) * max(1, height >> i) for i in range(smaller + 1))
	if form == EIGHT_BITS:
		return dots + (1024 if colours == FOUR_BYTES else 0)
	if form == FOUR_BITS:
		return (dots + 1) // 2 + {FOUR_BYTES: 64, TWO_BYTES: 32}.get(colours, 0)
	if form not in (FOUR_BYTES, THREE_BYTES, TWO_BYTES):
		raise FileError(f"a picture of the form {form:#x}")
	return dots * (4 - form)


def _colours(data: bytes, form: int, count: int) -> np.ndarray:
	"""Rows of red, green, blue, see-through. The PS2 calls 0x80 solid, we 0xFF."""
	if form == TWO_BYTES:
		v = np.frombuffer(data, "<u2", count).astype(np.uint32)
		return np.stack([(v & 31) * 255 // 31, (v >> 5 & 31) * 255 // 31, (v >> 10 & 31) * 255 // 31, (v >> 15) * 255], 1).astype(np.uint8)
	out = np.frombuffer(data, np.uint8, count * 4).reshape(count, 4).copy()
	out[:, 3] = np.minimum(out[:, 3].astype(np.uint32) * 2, 255)
	return out


def pixels(data: bytes, width: int, height: int, form: int, colours: int) -> bytes:
	"""The biggest version as rows of red, green, blue, see-through."""
	dots = width * height
	if form == EIGHT_BITS and colours == FOUR_BYTES:
		order = np.arange(256).reshape(8, 4, 8)[:, [0, 2, 1, 3]].ravel()   # in each 32 the chip has the second and the third 8 changed over (CSM1)
		return _colours(data, FOUR_BYTES, 256)[order][np.frombuffer(data, np.uint8, dots, 1024)].tobytes()
	if form == FOUR_BITS and colours in (FOUR_BYTES, TWO_BYTES):
		pairs = np.frombuffer(data, np.uint8, (dots + 1) // 2, 16 * (4 - colours))
		return _colours(data, colours, 16)[np.stack([pairs & 15, pairs >> 4], 1).ravel()[:dots]].tobytes()
	if form == THREE_BYTES:
		return np.concatenate([np.frombuffer(data, np.uint8, dots * 3).reshape(dots, 3), np.full((dots, 1), 255, np.uint8)], 1).tobytes()
	if form in (FOUR_BYTES, TWO_BYTES):
		return _colours(data, form, dots).tobytes()
	raise FileError(f"a picture of the form {form:#x} with colours {colours:#x}")


def parse_bundle(data: bytes) -> Tuple[Texture, ...]:
	"""A TXP0 packet, with or without the 8 bytes before it. The pictures lie one behind the other, without gaps, and the last one ends the file."""
	base = 0 if data[:4] == b"TXP0" else 8
	if data[base:base + 4] != b"TXP0" or (base and struct.unpack_from("<2I", data) != (9, len(data))):
		raise FileError("no pictures")
	zero, count = _numbers("<2I", data, base + 4, "the head of the pictures")
	places = _numbers(f"<{count}I", data, base + 12, "the list of pictures")
	if zero or (places and places[0] < 12 + 4 * count):
		raise FileError("no list of pictures")
	out = []
	for k, place in enumerate(places):
		at = base + place - 8
		end = base + places[k + 1] - 8 if k + 1 < count else len(data)
		kind, size, magic, zero, listed, colours, width, height, form, smaller, _, last, notes = _numbers("<2I4sIBBHHBBHH36s", data, at, f"picture {k}")
		if at < base or (kind, magic, zero, last) != (2, b"TMX0", 0, 0xFF00) or size < 64 or at + size != end or any(notes):
			raise FileError(f"picture {k} is not where the list says, or of another kind")
		if not width or not height or listed != (form in (EIGHT_BITS, FOUR_BITS)) or not (colours == FOUR_BYTES or (form, colours) == (FOUR_BITS, TWO_BYTES)):
			raise FileError(f"picture {k} has another form")
		if size - 64 != pixel_bytes(width, height, form, smaller, colours):
			raise FileError(f"picture {k} has the wrong size")
		out.append(Texture(width, height, pixels(_take(data, at + 64, size - 64, f"picture {k}"), width, height, form, colours)))
	return tuple(out)


# ---- models ----
class ModelItem(NamedTuple):
	"""A bone, and what hangs on it."""
	node_id: int
	parent: int
	rotation: tuple
	position: tuple
	scale: tuple
	commands: int          # where the list of its lists of pieces lies, or 0


class ModelAsset(NamedTuple):
	"""A material."""
	index: int
	flags: int
	fields: Tuple[Tuple[str, tuple], ...]


class ModelDraw(NamedTuple):
	offset: int
	asset: int
	quadwords: int         # its size, 16 bytes each
	packet: int


class ModelMesh(NamedTuple):
	triangles: tuple       # three corners and a fourth number
	positions: tuple
	normals: Optional[tuple]
	texcoords: Optional[tuple]
	attributes: Optional[tuple]
	colors: Optional[tuple]
	controls: Tuple[int, int]


# what a material may have, one bit each, in the order of the file: the names are the decomp's (decomp/tools/fld.py MODEL_ASSET_FIELDS)
FIELDS = (("word_01", "<I"), ("word_02", "<I"), ("resource_04", "<HH"), ("values_08", "<5f"), ("word_10", "<I"), ("resource_20", "<HH"), ("values_40", "<5f"), ("word_80", "<I"), ("scalar_100", "<f"),
	("scalar_200", "<f"), ("pair_400", "<2f"))
ITEM = struct.Struct("<HHIIi3fI4f4f4I")
MODEL = 2                  # the number of the models among a room's things (decomp/tools/fld_model.py build_gltf)


def read_items(data: bytes, at: int, end: int) -> Tuple[ModelItem, ...]:
	data = data[:end]
	count, *zeros = _numbers("<4I", data, at, "the list of bones")
	out = []
	for k, row in enumerate(ITEM.iter_unpack(_take(data, at + 16, ITEM.size * count, "the bones"))):
		mode, zero_a, zero_b, number, parent, *turn, zero_c = row[:9]
		border, lists, zero_d, zero_e = row[17:]
		if mode != 1 or number != k or not -1 <= parent < count or bool(border) != bool(lists) or any((*zeros, zero_a, zero_b, zero_c, zero_d, zero_e)):
			raise FileError(f"bone {k} is of another kind")
		if lists:
			_take(data, border, 24, "a bone's border")
			_take(data, lists, 4, "a bone's lists")
		out.append(ModelItem(k, parent, tuple(turn), row[9:13], row[13:17], lists))
	return tuple(out)


def read_assets(data: bytes, at: int, end: int) -> Tuple[ModelAsset, ...]:
	data = data[:end]
	(count,), at, out = _numbers("<I", data, at, "the materials"), at + 4, []
	for k in range(count):
		number, zero, flags = _numbers("<IHH", data, at, "a material")
		if number != k or zero or flags >> len(FIELDS):
			raise FileError(f"material {k} is of another kind")
		at += 8
		fields = []
		for bit, (name, form) in enumerate(FIELDS):
			if flags >> bit & 1:
				values = _numbers(form, data, at, "a material")
				at += struct.calcsize(form)
				if name == "resource_04" and values[1]:
					raise FileError(f"material {k} has a second picture where none belongs")
				fields.append((name, values[:1] if name == "resource_04" else values))
		out.append(ModelAsset(k, flags, tuple(fields)))
	return tuple(out)


def room_end(data: bytes) -> int:
	"""Where the data of a room's F1 part ends: behind it lies the list of its pointers."""
	version, name, end, again, pointers = _numbers("<I4s3I", data, 0, "a room")
	if version != 23 or name not in (b"FLD1", b"FLD2") or end != again or end < 64 or end + pointers != len(data):
		raise FileError("no room, or one of another version")
	return end


def room_models(data: bytes) -> List[Tuple[Tuple[ModelItem, ...], Tuple[ModelAsset, ...]]]:
	"""The bones and the materials of each model of a room."""
	end = room_end(data)
	inside, out = data[:end], []
	kinds, table = struct.unpack_from("<2I", data, 20)
	for kind, count, first in struct.iter_unpack("<3I", _take(inside, table, 12 * kinds, "the kinds of things")):
		for thing in struct.iter_unpack("<9I", _take(inside, first, 36 * count, "the things")):
			if thing[1] != kind:
				raise FileError("a thing of another kind than its list")
			if kind != MODEL or not thing[8]:
				continue
			zero, one, zero_a, zero_b, items, assets, zero_c, zero_d, motion = _numbers("<9I", inside, thing[8], "a model")
			if one != 1 or any((zero, zero_a, zero_b, zero_c, zero_d)) or not (items and assets and motion):
				raise FileError("a model of another kind")
			out.append((read_items(data, items, end), read_assets(data, assets, end)))
	return out


def draws_of(data: bytes, items: Sequence[ModelItem], materials: int) -> List[ModelDraw]:
	"""Each ready-made piece of a room's model once, in the order in which the bones' lists name them."""
	data, seen, out = data[:room_end(data)], set(), {}
	for item in items:
		at, lists = item.commands, []
		while at and (one := _numbers("<I", data, at, "a list of pieces")[0]):
			lists.append(one)
			at += 4
		for one in lists:
			if one in seen:
				continue
			seen.add(one)
			count = _numbers("<HH", data, one, "a list of pieces")[0]
			for where in _numbers(f"<{count}I", data, one + 4, "a list of pieces"):
				kind, size, material, packet, zero = _numbers("<IHHII", data, where, "a piece")
				if kind != 1 or zero or material >= materials:
					raise FileError("a piece of another kind")
				_take(data, packet, size * 16, "a piece")
				out.setdefault(where, ModelDraw(where, material, size, packet))
	return list(out.values())


# the forms of an "unpack" order for the PS2's vector chip (EE manual, VIF codes): its letter, and how a row looks
FLAGS, PLACES, TWO, FOUR, BYTES = (0xD, "<4H"), (0x8, "<3f"), (0x4, "<2f"), (0xC, "<4f"), (0xE, "<4B")
START = 0x1400             # "start the program at ...", the order's upper half


def read_meshes(data: bytes, at: int, size: int) -> Tuple[ModelMesh, ...]:
	"""A piece that was made ready for the vector chip: groups of a head, triangles, places, and then what it has of normals, texture places (two numbers or four) and colours."""
	packet, at, out = _take(data, at, size, "a piece"), 0, []
	if not size or size % 16:
		raise FileError("a piece of a broken size")
	row = 0

	def rows(kind: Tuple[int, str], count: int, must: bool = True) -> Optional[tuple]:
		"""The next order, when it unpacks count rows of this form to where the last ones ended."""
		nonlocal at, row
		letter, form = kind
		order = (0x60 | letter) << 24 | (count & 255) << 16 | 0xC000 | row
		if not 0 < count <= 256 or row > 0x3FF or packet[at:at + 4] != struct.pack("<I", order):
			if must or not 0 < count <= 256 or row > 0x3FF:
				raise FileError("a piece with another order")
			return None
		values = tuple(struct.iter_unpack(form, _take(packet, at + 4, count * struct.calcsize(form), "a piece")))
		at += 4 + count * struct.calcsize(form)
		row += count
		return values

	while any(packet[at:at + 4]):
		row = 0
		count, corners, *controls = rows(FLAGS, 1)[0]
		triangles = rows(BYTES, count)
		if any(max(t[:3]) >= corners for t in triangles):
			raise FileError("a triangle without a corner")
		places = rows(PLACES, corners)
		normals = rows(PLACES, corners, False)
		two = rows(TWO, corners, False)
		four = None if two else rows(FOUR, corners, False)
		colours = rows(BYTES, corners, False)
		if _numbers("<HH", packet, at, "a piece")[1] != START:
			raise FileError("a piece without a start")
		at += 4
		out.append(ModelMesh(triangles, places, normals, two, four, colours, tuple(controls)))
	if any(packet[at:]) or len(packet) - at > 12:
		raise FileError("a piece with something behind it")
	return tuple(out)
