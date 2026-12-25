#!/usr/bin/env python3
"""The disc's films as files the PSP's own video part can play: films/<NAME>.film, on the card only.

💡 A film reel with the sound strip glued on again, a little ahead of its picture, so a short hiccup is not heard.

The disc has them in a form only the PS2's video chip reads (IPU). tools/movie_convert.py (DDS-port's) takes picture and sound apart, ffmpeg makes the picture new, this file weaves them together.
The picture's settings are those the Persona 4 port plays on a real PSP (refs/persona4-psp/docs/video_resources.md, "Conversion"): H.264 Baseline, level 3.0, one picture to look back at, none ahead,
480 by 272. Each film fills all of that, whatever its shape: where and how wide it is shown is told by the game, not by the file.

The file, all numbers little endian:
  64 bytes      "PPFM", then 15 words: version 1, width, height, pictures, screen beats a picture (2), bytes of the two settings, the biggest packet, the biggest piece of sound, sound rate (0: silent),
                pictures the sound is ahead, bytes of the whole file, 4 words 0
  settings      the encoder's two (SPS, PPS), filled up to whole 4 bytes
  a picture     bytes of its packet, bytes of the sound; the sound (16 bits, two sides); the packet (each part with its length before it, 4 bytes, big end first), filled up to whole 4 bytes

  film_pack.py [--only E607_001,TITLE] [--out <folder>] [--jobs 2] [--force] [--check]
Game data: the result stays outside the repo.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import movie_convert as mc  # noqa: E402

OUT = Path("G:/Ports/DDS-PSP-data/films")
HEAD = struct.Struct("<4s15I")
MAGIC, VERSION = b"PPFM", 1
WIDTH, HEIGHT = 480, 272
BEATS = 2                                       # the game shows a film's picture for 60 / 30 of its beats (decomp/src/dds1/game/code_0026EC90.c, playbackCadenceStep 30)
RATE = 44100                                    # what the PSP's voice mixer gives out (platform/psp/music.c)
AHEAD = 6                                       # pictures: a fifth of a second, for a decoder that is late once. A late card is the reader's belt's work (platform/psp/film.c). A port choice
MOST_PACKET = 64 * 1024                         # the player's place for one (platform/psp/film.c), a port choice
MOST_SETTINGS = 256
MOST_SOUND = 48 * 1024                          # one piece: the first has the sound of AHEAD + 1 pictures, 41 KB


class FilmError(Exception):
	"""A film that cannot be made or read, with the reason in plain words."""


def samples_before(picture: int) -> int:
	"""How much sound there is before this picture: the screen has 60000/1001 beats a second."""
	return (picture * BEATS * 1001 * RATE + 30000) // 60000


def packets(stream: bytes) -> Tuple[bytes, bytes, List[bytes]]:
	"""The encoder's stream taken apart: its two settings, and a packet for each picture."""
	parts, at = [], stream.find(b"\0\0\1")
	while at >= 0:
		after = stream.find(b"\0\0\1", at + 3)
		parts.append(stream[at + 3:after if after >= 0 else len(stream)].rstrip(b"\0"))
		at = after
	settings, out = {}, []
	for part in parts:
		kind = part[0] & 31 if part else -1
		if kind in (7, 8):
			if settings.setdefault(kind, part) != part:
				raise FilmError("the settings change within the film")
		elif kind in (1, 5):
			if len(settings) < 2 or len(part) < 2:
				raise FilmError("a picture before the settings")
			if part[1] & 0x80 or not out:       # "first block of this part" is 0, written as one bit: a new picture
				out.append(bytearray())
			out[-1] += struct.pack(">I", len(part)) + part
		elif kind not in (6, 9):                # notes of the encoder, marks between pictures
			raise FilmError(f"a part of kind {kind}")
	if not out:
		raise FilmError("no picture in the stream")
	if settings[7][1] != 66:                    # profile_idc of Baseline
		raise FilmError(f"profile {settings[7][1]}, not Baseline")
	return settings[7], settings[8], [bytes(p) for p in out]


@dataclass
class Film:
	frames: int
	beats: int
	most_packet: int
	most_sound: int
	rate: int
	ahead: int
	file_bytes: int
	sps: bytes = b""
	pps: bytes = b""
	sound: List[bytes] = field(default_factory=list)
	packets: List[bytes] = field(default_factory=list)


def fill(data: bytes) -> bytes:
	return data + bytes(-len(data) % 4)


def write_film(path: Path, sps: bytes, pps: bytes, pictures: List[bytes], pcm: bytes) -> int:
	"""pcm: 16 bits, two sides, RATE; empty for a silent film. Too short: silence behind it. Too long: cut."""
	if not pictures or not all(pictures):
		raise FilmError("no pictures, or an empty one")
	if max(map(len, pictures)) > MOST_PACKET:
		raise FilmError(f"a picture of {max(map(len, pictures))} bytes, the player has {MOST_PACKET}")
	if len(sps) + len(pps) > MOST_SETTINGS:
		raise FilmError("settings too long")
	if len(pcm) % 4:
		raise FilmError("the sound does not end on a whole sample")
	n = len(pictures)
	ends = [4 * samples_before(min(k + 1 + AHEAD, n)) for k in range(n)]
	pcm = pcm[:ends[-1]].ljust(ends[-1], b"\0") if pcm else b""
	sound = [pcm[a:b] for a, b in zip([0] + ends, ends)]
	if max(map(len, sound)) > MOST_SOUND:
		raise FilmError(f"a piece of sound of {max(map(len, sound))} bytes, the player has {MOST_SOUND}")
	body = fill(sps + pps) + b"".join(struct.pack("<II", len(p), len(s)) + s + fill(p) for p, s in zip(pictures, sound))
	head = HEAD.pack(MAGIC, VERSION, WIDTH, HEIGHT, n, BEATS, len(sps), len(pps), max(map(len, pictures)), max(map(len, sound)), RATE if pcm else 0, AHEAD, HEAD.size + len(body), 0, 0, 0)
	part = path.with_suffix(".part")
	part.write_bytes(head + body)
	os.replace(part, path)                      # a run that is stopped leaves no half file under the right name
	return len(head) + len(body)


def read_film(path: Path) -> Film:
	data = path.read_bytes()
	if len(data) < HEAD.size:
		raise FilmError("too short for a film")
	magic, version, width, height, frames, beats, sps, pps, most_packet, most_sound, rate, ahead, size, *_ = HEAD.unpack_from(data)
	if magic != MAGIC or version != VERSION or (width, height) != (WIDTH, HEIGHT):
		raise FilmError("not a film of this version")
	if size != len(data):
		raise FilmError(f"{len(data)} bytes, it should have {size}: cut off")
	film = Film(frames, beats, most_packet, most_sound, rate, ahead, size)
	at = HEAD.size
	film.sps, film.pps = data[at:at + sps], data[at + sps:at + sps + pps]
	at += (sps + pps + 3) & ~3
	for _ in range(frames):
		if at + 8 > size:
			raise FilmError("fewer pictures than it says")
		packet, sound = struct.unpack_from("<II", data, at)
		at += 8
		film.sound.append(data[at:at + sound])
		film.packets.append(data[at + sound:at + sound + packet])
		at += sound + (packet + 3 & ~3)
	if at != size:
		raise FilmError("more in it than its pictures")
	return film


# ---- with ffmpeg ----

LOW = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)   # the PC is shared


def run(cmd: List[object], **more) -> subprocess.CompletedProcess:
	res = subprocess.run([str(c) for c in cmd], capture_output=True, creationflags=LOW, **more)
	if res.returncode:
		raise FilmError(f"{Path(str(cmd[0])).name}: {res.stderr.decode(errors='replace').strip()[-300:]}")
	return res


def take_apart(iso_path: Path, entry: "mc.IsoEntry", work: Path) -> Tuple["mc.IpuInfo", int, bytes]:
	"""The film's picture stream into work/video.ipu; its size and count, and the sound as RATE samples (through ffmpeg when the disc has another rate)."""
	ipu = work / "video.ipu"
	with mc.Iso(iso_path) as iso:
		f = iso.open_file(entry)
		plan, hdr, info = mc.plan_movie(iso, entry)
		if hdr is None:
			ipu.write_bytes(f.read(0, info.stream_bytes))
			return info, plan.fps, b""
		with open(ipu, "wb") as out:
			adpcm = mc.demux_ips(f.read, hdr, out)
	with open(ipu, "rb") as f:
		info = mc.parse_ipum(f.read(mc.IPUM_HEADER_BYTES))
	os.truncate(ipu, min(info.stream_bytes, ipu.stat().st_size))
	if not hdr.has_audio:
		return info, hdr.fps, b""
	pcm = mc.interleave_pcm(mc.decode_channels(mc.deinterleave(adpcm, hdr.channels, hdr.interleave)))
	wav = work / "sound.wav"
	mc.write_wav(wav, pcm, hdr.channels, hdr.rate)
	return info, hdr.fps, run([FFMPEG, "-v", "error", "-nostdin", "-i", wav, "-ar", RATE, "-ac", 2, "-f", "s16le", "-"]).stdout


def make(iso_path: Path, entry: "mc.IsoEntry", out_dir: Path, work_root: Path) -> str:
	name, start = mc.movie_name(entry.path), time.monotonic()
	with tempfile.TemporaryDirectory(prefix=f"film_{name}_", dir=work_root) as d:
		work = Path(d)
		info, fps, pcm = take_apart(iso_path, entry, work)
		if fps != 60 // BEATS:
			raise FilmError(f"{name}: {fps} pictures a second")
		crf = 20
		while True:
			run([FFMPEG, "-v", "error", "-nostdin", "-y", "-r", "30000/1001", "-f", "ipu", "-i", work / "video.ipu", "-vf", f"scale={WIDTH}:{HEIGHT}:flags=lanczos,setsar=1", "-c:v", "libx264", "-profile:v", "baseline",
				"-level:v", "3.0", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", crf, "-maxrate", "1500k", "-bufsize", "1500k", "-bf", "0", "-refs", "1", "-g", "30", "-x264-params", "bframes=0:ref=1:weightp=0:slices=1",
				"-threads", 4, "-r", "30000/1001", "-f", "h264", work / "video.264"])
			sps, pps, pictures = packets((work / "video.264").read_bytes())
			if max(map(len, pictures)) <= MOST_PACKET or crf > 34:
				break
			crf += 4                            # one picture too big for the player: a bit coarser
		if len(pictures) != info.frames:
			raise FilmError(f"{name}: {len(pictures)} pictures made of {info.frames}")
		size = write_film(out_dir / f"{name}.film", sps, pps, pictures, pcm)
	return f"{name}: {info.width} x {info.height}, {info.frames} pictures ({info.frames * BEATS * 1001 / 60000:.1f} s), {'sound' if pcm else 'silent'}, {size:,} bytes, biggest packet {max(map(len, pictures)):,}, quality {crf}, {time.monotonic() - start:.0f} s"


def check(iso_path: Path, entry: "mc.IsoEntry", out_dir: Path, work_root: Path) -> str:
	"""The finished film against the disc: another decoder makes pictures of both, and ffmpeg measures how alike they are (SSIM, 1 is the same)."""
	name = mc.movie_name(entry.path)
	film = read_film(out_dir / f"{name}.film")
	with tempfile.TemporaryDirectory(prefix=f"film_{name}_", dir=work_root) as d:
		work = Path(d)
		info, _, pcm = take_apart(iso_path, entry, work)
		plain = bytearray()
		for k, packet in enumerate(film.packets):
			if k == 0:
				plain += b"\0\0\0\1" + film.sps + b"\0\0\0\1" + film.pps
			at = 0
			while at < len(packet):
				size = int.from_bytes(packet[at:at + 4], "big")
				plain += b"\0\0\0\1" + packet[at + 4:at + 4 + size]
				at += 4 + size
		(work / "back.264").write_bytes(plain)
		said = run([FFMPEG, "-nostdin", "-r", "30", "-f", "h264", "-i", work / "back.264", "-r", "30", "-f", "ipu", "-i", work / "video.ipu", "-lavfi", f"[1:v]scale={WIDTH}:{HEIGHT}:flags=lanczos,setsar=1[b];[0:v]setsar=1[a];[a][b]ssim",
			"-f", "null", "-"]).stderr.decode(errors="replace")
	alike = [line for line in said.splitlines() if "SSIM" in line][-1].split("All:")[1].split()[0]
	whole = 4 * samples_before(film.frames)
	same = b"".join(film.sound) == (pcm[:whole].ljust(whole, b"\0") if pcm else b"")
	if film.frames != info.frames or not same or float(alike) < .9:
		raise FilmError(f"{name}: pictures {film.frames} of {info.frames}, sound {'the same' if same else 'DIFFERENT'}, alike {alike}")
	return f"{name}: all {film.frames} pictures, alike {alike}, sound the same"


FFMPEG = mc.find_ffmpeg()


def main(argv: Optional[Sequence[str]] = None) -> int:
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--iso", type=Path, default=mc.ISO_DIR / mc.DISCS["dds1"])
	ap.add_argument("--out", type=Path, default=OUT)
	ap.add_argument("--only", default="")
	ap.add_argument("--jobs", type=int, default=2)
	ap.add_argument("--force", action="store_true")
	ap.add_argument("--check", action="store_true", help="compare finished films with the disc")
	args = ap.parse_args(argv)
	if mc.inside_repo(args.out):
		ap.error("the films are game data, they stay outside the repo")
	if not FFMPEG:
		ap.error("no ffmpeg")
	args.out.mkdir(parents=True, exist_ok=True)
	work = args.out / "work"                    # not the system's own folder for such files: that is on C:
	work.mkdir(exist_ok=True)
	with mc.Iso(args.iso) as iso:
		entries = iso.movies()
	wanted = {n.strip().upper() for n in args.only.split(",") if n.strip()}
	entries = [e for e in entries if not wanted or mc.movie_name(e.path) in wanted]
	if wanted - {mc.movie_name(e.path) for e in entries}:
		ap.error("not on the disc: " + ", ".join(sorted(wanted - {mc.movie_name(e.path) for e in entries})))
	if not args.check and not args.force:
		entries = [e for e in entries if not (args.out / f"{mc.movie_name(e.path)}.film").exists()]
	failed = 0
	with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
		for job in concurrent.futures.as_completed([pool.submit(check if args.check else make, args.iso, e, args.out, work) for e in entries]):
			try:
				print(job.result(), flush=True)
			except (FilmError, mc.MovieError, OSError) as e:
				failed += 1
				print(f"FAILED: {e}", flush=True)
	print(f"{len(entries) - failed} done, {failed} failed")
	return 1 if failed else 0


if __name__ == "__main__":
	sys.exit(main())
