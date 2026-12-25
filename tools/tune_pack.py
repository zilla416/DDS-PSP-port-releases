"""The streamed music (battle music, jingles, the title) for the PSP: one file of ADPCM that the PSP's own voice mixer plays without any unpacking.

	python3 tools/tune_pack.py <folder of the .at3 files> <folder of their samples, .pcm> <out.pack, outside the repo> [--only NAME ...]

The game streams ATRAC3 files (/soundat3 on the disc). The samples come from DDS-port's tools/at3_pcm.py (16 bits, left and right in turn, 48000 a second, 1024 a frame).
The PSP's mixer (sceSasCore) plays the PlayStation's ADPCM: 28 samples in 16 bytes, as port/standins/adpcm.c reads it. How the PSP finds a track: platform/psp/tune_ring.h.

The file, little endian: "TUN1", version, tracks, bytes of an entry; the entries, sorted by key: key, frames, bytes of an ATRAC3 frame (u16), channels (u16), offset, chunks,
name (12 letters at most). A track is chunks of 7 frames (7 x 1024 samples = 256 blocks of 28): 4096 bytes left, then 4096 bytes right. The key is made from the .at3 file's bytes
(key below), because that file is what the game holds in its memory when it starts a track.
A block normally leans on the two samples before it. The first block of each frame does not, so a loop may jump to any frame.
The output is converted game data: it never goes into git.
"""
import argparse
import struct
import sys
from collections import namedtuple
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
FRAME, BLOCK, CHUNK_FRAMES, CHUNK_BLOCKS, CHUNK_BYTES, SECTOR = 1024, 28, 7, 256, 4096, 2048   # 7 x 1024 = 256 x 28
MAGIC, VERSION, HEAD, ENTRY, NAME = b"TUN1", 1, 16, 32, 12
ROW = "<2I2H2I12s"
FRAME_BYTES = (384, 192, 96)      # decomp/src/dds1/game/code_00269C10.c:29-31
KEY_WORDS = 1024                  # the PSP reads this many words of a file of up to a megabyte: enough to tell the tracks apart (write checks that)
WEIGHTS = np.array(((0, 0), (60, 0), (115, -52), (98, -55), (122, -60)), np.int32)   # port/standins/adpcm.c
Entry = namedtuple("Entry", "key frames frame_bytes channels offset chunks name")


def key(data):
	"""FNV-1a over 1024 words spread evenly over the file, then its size."""
	words = np.frombuffer(data[:len(data) // 4 * 4], "<u4")
	h = 0x811C9DC5
	for k in range(KEY_WORDS):
		h = (h ^ int(words[k * len(words) // KEY_WORDS])) * 0x01000193 & 0xFFFFFFFF
	return (h ^ len(data)) * 0x01000193 & 0xFFFFFFFF


def first_block(frame):
	return frame // CHUNK_FRAMES * CHUNK_BLOCKS + frame % CHUNK_FRAMES * FRAME // BLOCK


def decode(data, history=(0, 0)):
	"""The samples of ADPCM blocks, as port/standins/adpcm.c makes them."""
	a, b = history
	out = []
	for at in range(0, len(data), 16):
		shift, (k0, k1) = min(data[at] & 15, 12), WEIGHTS[min(data[at] >> 4, 4)].tolist()
		for j in range(BLOCK):
			nibble = data[at + 2 + j // 2] >> 4 * (j & 1) & 15
			v = (((nibble ^ 8) - 8) * 4096 >> shift) + (k0 * a + k1 * b + 32 >> 6)
			a, b = max(-32768, min(32767, v)), a
			out.append(a)
	return np.array(out, "<i2")


def encode(pcm):
	"""(samples, channels) of 16 bits -> (channels, blocks, 16) bytes. All chunks are made side by side: each begins without a history."""
	n, channels = pcm.shape
	chunks = -(-n // (CHUNK_BLOCKS * BLOCK))
	x = np.zeros((chunks * CHUNK_BLOCKS * BLOCK, channels), np.int32)
	x[:n] = pcm
	x = x.T.reshape(channels * chunks, CHUNK_BLOCKS, BLOCK)   # a lane per chunk and channel
	lanes = len(x)
	free = {f * FRAME // BLOCK for f in range(CHUNK_FRAMES)}   # the first block of a frame
	a, b = np.zeros(lanes, np.int32), np.zeros(lanes, np.int32)
	out = np.zeros((lanes, CHUNK_BLOCKS, 16), np.uint8)
	pick = np.arange(lanes)
	for block in range(CHUNK_BLOCKS):
		want = x[:, block]
		filters = 1 if block in free else len(WEIGHTS)
		k0, k1 = WEIGHTS[:filters, 0][:, None], WEIGHTS[:filters, 1][:, None]
		past = np.concatenate((b[:, None], a[:, None], want), 1)
		rest = np.abs(want[None] - ((k0[:, None] * past[None, :, 1:-1] + k1[:, None] * past[None, :, :-2] + 32) >> 6)).max(2)
		# the finest step whose largest nibble (7) still reaches the largest rest; the samples the decoder will have differ a little, so one coarser is tried as well
		fine = np.clip(np.floor(np.log2(7 * 4096 / np.maximum(rest, 1))).astype(np.int32), 0, 12)
		shift = np.stack((fine, np.maximum(fine - 1, 0)), 1).reshape(-1, lanes)         # tries x lanes
		w0, w1 = np.repeat(k0, 2, 0), np.repeat(k1, 2, 0)
		p, q = np.broadcast_to(a, shift.shape), np.broadcast_to(b, shift.shape)
		error, nibbles = np.zeros(shift.shape), np.zeros((BLOCK,) + shift.shape, np.int8)
		step = 4096 >> shift
		for j in range(BLOCK):
			guess = (w0 * p + w1 * q + 32) >> 6
			nib = np.clip((want[:, j] - guess + (step >> 1)) >> (12 - shift), -8, 7)
			got = np.clip((nib * 4096 >> shift) + guess, -32768, 32767)
			error += (got - want[:, j]).astype(np.float64) ** 2
			nibbles[j], q, p = nib, p, got
		best = error.argmin(0)
		a, b = p[best, pick].copy(), q[best, pick].copy()
		nib = nibbles[:, best, pick].T & 15
		out[:, block, 0] = best // 2 << 4 | shift[best, pick]
		out[:, block, 1] = 2      # "inside a loop": the PSP plays from a ring and sets the flags of its first and last block itself
		out[:, block, 2:] = nib[:, 0::2] | nib[:, 1::2] << 4
	return out.reshape(channels, chunks * CHUNK_BLOCKS, 16)


def frame_bytes_of(name, size, samples):
	"""The game's frame sizes are 384, 192 and 96: the one that fits the number of samples."""
	for fb in FRAME_BYTES:
		if size % fb == 0 and size // fb * FRAME == samples:
			return fb
	raise ValueError(f"{name}: {samples} samples are not the samples of {size // 192} frames, and no other frame size fits")


def write(at3, pcm, out, only=()):
	"""Returns the number of tracks. Files with the same bytes are stored once."""
	out = Path(out).resolve()
	if REPO == out.parent or REPO in out.parents:
		raise ValueError(f"{out} is in the repo: converted game data stays outside")
	rows, seen = [], {}
	for path in sorted(p for p in Path(at3).iterdir() if p.suffix.lower() == ".at3" and (not only or p.stem in only)):
		raw, samples = path.read_bytes(), Path(pcm) / f"{path.stem}.pcm"
		if not raw:
			raise ValueError(f"{path.stem}: an empty file")
		if not samples.exists():
			raise ValueError(f"{path.stem}: no samples in {pcm}")
		fb = frame_bytes_of(path.stem, len(raw), samples.stat().st_size / 4)
		k = key(raw), len(raw) // fb
		if k in seen:
			if seen[k] != raw:
				raise ValueError(f"{path.stem} and another track have the same key")
			continue
		seen[k] = raw
		rows.append((k[0], k[1], fb, path.stem, samples))
	if not rows:
		raise ValueError(f"no .at3 files in {at3}")
	rows.sort(key=lambda r: r[:2])
	part, entries = Path(str(out) + ".part"), []
	try:
		with open(part, "wb") as f:
			f.write(bytes(-(-(HEAD + ENTRY * len(rows)) // SECTOR) * SECTOR))
			for k, frames, fb, name, samples in rows:
				x = np.fromfile(samples, "<i2").reshape(-1, 2)
				if (x[:, 0] == x[:, 1]).all():
					x = x[:, :1]          # a mono track was written twice side by side (at3_pcm.py)
				blocks = encode(x)
				chunks = blocks.shape[1] // CHUNK_BLOCKS
				entries.append(struct.pack(ROW, k, frames, fb, len(blocks), f.tell(), chunks, name.encode()[:NAME]))
				f.write(blocks.reshape(len(blocks), chunks, CHUNK_BYTES).transpose(1, 0, 2).tobytes())
			f.seek(0)
			f.write(struct.pack("<4s3I", MAGIC, VERSION, len(rows), ENTRY) + b"".join(entries))
		part.replace(out)
	finally:
		part.unlink(missing_ok=True)
	return len(rows)


def read_index(blob):
	magic, version, count, entry = struct.unpack_from("<4s3I", blob)
	if (magic, version, entry) != (MAGIC, VERSION, ENTRY):
		raise ValueError("not a tune pack")
	rows = [struct.unpack_from(ROW, blob, HEAD + ENTRY * k) for k in range(count)]
	return [Entry(*r[:6], r[6].rstrip(b"\0").decode()) for r in rows]


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("at3", type=Path)
	ap.add_argument("pcm", type=Path)
	ap.add_argument("out", type=Path)
	ap.add_argument("--only", nargs="+", default=())
	a = ap.parse_args()
	try:
		n = write(a.at3, a.pcm, a.out, a.only)
	except (OSError, ValueError) as e:
		sys.exit(f"tune_pack: {e}")
	print(f"{n} tracks, {a.out.stat().st_size} bytes")


if __name__ == "__main__":
	main()
