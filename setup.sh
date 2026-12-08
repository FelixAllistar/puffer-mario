#!/bin/bash
# One-time setup from your own copies of the inputs (none of them ship with this repository):
#   inputs/smb1.nes                   Super Mario Bros. (Japan, USA) NES ROM
#   inputs/smbdis.asm                 doppelganger's annotated SMB disassembly (SMBDIS.ASM)
#   inputs/smb_warpless_aknell.fm2    TASVideos publication 3728M (warpless SMB1, FCEUX movie)
# Each is checked by SHA-256. Then this generates the recompiled game (C++/CUDA) from the ROM, builds the
# NES reference core, the start-state banks, the real-game evaluator and the trainer. Everything generated
# stays in build/, which is git-ignored: it contains code and data derived from the ROM.
set -euo pipefail
cd "$(dirname "$0")"
check() {
    local path=$1 want=$2 what=$3
    [ -f "$path" ] || { echo "setup: missing $path ($what)" >&2; exit 1; }
    local got; got=$(sha256sum "$path" | cut -d' ' -f1)
    [ "$got" = "$want" ] || { echo "setup: $path has SHA-256 $got, expected $want ($what)" >&2; exit 1; }
}
check inputs/smb1.nes 0b3d9e1f01ed1668205bab34d6c82b0e281456e137352e4f36a9b2cfa3b66dea "NES ROM"
check inputs/smbdis.asm e5c17c42783f430029ab90aa37c73d51c2c320898e533b3ff196dad38c50ae42 "SMBDIS.ASM"
check inputs/smb_warpless_aknell.fm2 99419de008da6fee1f944c3b14b1f2f6d011b2089aa8be6cc56a46768c66ffff "TASVideos 3728M movie"

# The tools read these fixed paths.
mkdir -p ocean/retro/roms build/mario_sim/reference
ln -sf ../../../inputs/smb1.nes ocean/retro/roms/smb1_ntsc.nes
ln -sf ../../../inputs/smbdis.asm build/mario_sim/reference/smbdis_complete.asm

JOBS=${JOBS:-$(nproc)}
RAYLIB=raylib-5.5_linux_amd64   # the bank tools and the trainer link it
if [ ! -d $RAYLIB ]; then
    echo "== downloading $RAYLIB"
    curl -sL "https://github.com/raysan5/raylib/releases/download/5.5/$RAYLIB.tar.gz" | tar xz
fi
echo "== NES reference core"
make -C ocean/retro -j"$JOBS" library
echo "== recompiled game (generated from the ROM; a few minutes)"
make -f ocean/mario_sim/runtime.mk -j"$JOBS" cpu bank-builder
echo "== level-start bank"
[ -f build/mario_sim/runtime/generated/bank.bin ] || build/mario_sim/runtime/build_bank build/mario_sim/runtime/generated 16 73
echo "== route bank (route pairs and maze loop table from the movie)"
make -f ocean/mario_sim/fpg.mk -j"$JOBS" build/mario_sim/fpg/build_practice_bank build/mario_sim/fpg/sim2rom
[ -f build/mario_sim/practice/bank.bin ] || build/mario_sim/fpg/build_practice_bank build/mario_sim/practice --route-only --route inputs/smb_warpless_aknell.fm2
echo "== trainer"
./build.sh
echo "setup: done. Train with:  OMP_NUM_THREADS=\$(grep -m1 '^num_threads' config/mario_sim.ini | cut -d= -f2) ./puffer train"
