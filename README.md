# DDS PSP port: public test builds

Builds of the PSP port of Digital Devil Saga (dds1). The latest build is on the [Releases](../../releases) page.

This repo holds the program and the scripts that make its data, nothing from the game: no disc image, no saves, no music or movies. You make those yourself from your own disc, and they stay on your memory card. Even the program is not whole without your disc: the tables of the game's own executable are left out, and the script puts them back from your image. One thing in the download is the game's own art, by Atlus: the icon and the background you see in the PSP's menu.

⚠️ This is an early test build, not a finished port. Expect glitches, and save often.

Megaten Vita Ports Discord server: https://discord.gg/TGetAmNaHE

## What you need

- **A PSP with 64 MB of memory:** PSP-2000, PSP-3000, PSP Go or PSP Street. The PSP-1000 has 32 MB, the game does not fit. So far it was tried on a **PSP Go**, and by a tester on a **PSP-3000**. If you have another model, your report is worth a lot.
- **Custom firmware.** Tried with ARK-5 only.
- **4 GB free on the memory card.**
- Your own disc image of **Digital Devil Saga (USA)**, a plain `.iso` (SLUS-20974). Other regions and DDS2 are refused.
- On a PC: Python 3.9 or newer (python.org), numpy (`pip install numpy`) and ffmpeg, a full build. On Windows: `winget install Gyan.FFmpeg`, then open a new command window. About 8 GB of free space while it works.

## Setting up the game

1. Download the newest `dds1_psp*.zip` from [Releases](../../releases) and unpack it.
2. In that folder:

```
python tools/player_data.py --iso "D:\Games\Digital Devil Saga (USA).iso"
```

It makes everything from your image: the rooms and people in a form the PSP can draw, the music, the films, a smaller disc image and the program. On our PC that took about half an hour, with other work beside it. You may stop it, the next run goes on where it was. `--skip-films` leaves the films out, and the game then skips them.

3. It writes a folder `dds1_psp` next to the image. Connect the PSP over USB and copy the folder `PSP` in it to the root of the memory card. The card should then hold:

```
PSP/GAME/DDS1PORT/EBOOT.PBP       the program
PSP/GAME/DDS1PORT/dds1.iso        the smaller disc image
PSP/GAME/DDS1PORT/rooms.shelf     rooms
PSP/GAME/DDS1PORT/people4.shelf   people, demons and spells
PSP/GAME/DDS1PORT/tunes.pack      music
PSP/GAME/DDS1PORT/films/          films
PSP/GAME/DDS1PORT/play.cfg        settings
PSP/GAME/DDS1PORT/runs.txt        the start list
PSP/GAME/DDS1PORT/splash.pack     the start screen with the credits. Without it the game does not start
PSP/GAME/DDS1PORT/saves/          your saves
```

4. Start **DDS1 PSP port** from the PSP's Game menu.

## Updating to a new build

You do not make everything again. With the game on your memory card already:

1. Unpack the new zip and connect the PSP over USB.
2. In the new folder, with the letter of your memory card in place of `H:`

```
python tools/player_data.py --iso "D:\Games\Digital Devil Saga (USA).iso" --update H:\
```

It writes the new program onto the card, which takes seconds. Your saves stay. It reads the original `.iso` for that, so keep it. You may delete the folder `dds1_psp` on your PC.

- Did you change something in `play.cfg`? Your old one is then on the card as `play_old.cfg`.
- Sometimes a new build needs other rooms, music or films. Then the command says so and changes nothing. Run it once without `--update` and copy the folder `PSP` to the card, as the first time. Is `dds1_psp` still on your PC? Then it only makes again what changed.
- Copy `PSP/GAME/DDS1PORT/saves` somewhere safe now and then, all the same.

## Good to know

- HOME ends the game.
- The PSP hangs in a film? Start the game and hold **R** until the logos come: then there are no films.
- Trouble with the voices? Open `play.cfg` on the card and change `speech 1` to `speech 0`.
- Do not let the PSP go to sleep while a film runs.

## Support development for the SMT Vita ports: https://ko-fi.com/zilla416  ❤️

## Reporting a problem

- In https://discord.gg/TGetAmNaHE #feedback say what happened and where in the game, which PSP you have, which custom firmware, and which build (the release name, for example `psp22`).
- Copy the newest `log_*.txt` from `PSP/GAME/DDS1PORT` and send it, and `crash_*.txt` if there is one. Each start writes a log of its own. You may delete old ones.
- A photo of the screen helps.
- Something flickers or looks wrong for a moment? Hold **L** and **R** and press **SELECT**. The game waits a moment and keeps six pictures in a row on the card. Send the new `shot_*.raw` files with the log. (From `psp22` on.)

## Other people's work

See [THIRD_PARTY.md](THIRD_PARTY.md).
