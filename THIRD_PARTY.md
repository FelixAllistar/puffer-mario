# Third-party code and inputs

| What | Where | License |
|---|---|---|
| PufferLib 5.0 trainer (C/CUDA), modified | `src/` | MIT, Copyright (c) 2022 PufferAI (`LICENSE.PufferLib`) |
| QuickNES core by Shay Green (blargg), modified | `ocean/retro/nes_emu/` | LGPL-2.1-or-later (`ocean/retro/nes_emu/COPYING`) |
| emu2413 (inside the QuickNES core) | `ocean/retro/nes_emu/emu2413*` | permissive notice in the file headers |
| raylib 5.5 | downloaded by `build.sh` | zlib |

Not included, and never to be committed (you supply your own copies; `setup.sh` checks their hashes):

- the Super Mario Bros. ROM (Nintendo);
- SMBDIS.ASM, doppelganger's annotated disassembly of the game;
- the TASVideos warpless movie (publication 3728M), used only for its route through the mazes.

Everything `setup.sh` generates (the recompiled game, start-state banks) contains code or data derived
from the ROM and stays in the git-ignored `build/` directory.
