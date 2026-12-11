# Real-NES evaluators (sim2rom & sim2rom_video). Run from repository root after ./setup.sh:
#   make -f ocean/mario_sim/fpg.mk build/mario_sim/fpg/sim2rom
#   make -f ocean/mario_sim/fpg.mk build/mario_sim/fpg/sim2rom_video
OUT ?= build/mario_sim/fpg
SRC := ocean/mario_sim
CPU := build/mario_sim/runtime/logic_cpu.a
SIM_DEPS := $(SRC)/rom_check.h $(SRC)/pipe_start.h $(SRC)/curriculum.h $(SRC)/policy.h $(SRC)/table.h $(SRC)/observation.h $(SRC)/policy_shape.h $(SRC)/game.h $(OUT)/policy.o $(CPU) build/retro/libquicknes.a
SIM_FLAGS := -O2 -std=c++17 -Iocean/mario_sim -Isrc -Iraylib-5.5_linux_amd64/include -Iocean/retro/nes_emu
SIM_LIBS := $(OUT)/policy.o $(CPU) build/retro/libquicknes.a raylib-5.5_linux_amd64/lib/libraylib.a -Wl,--allow-shlib-undefined -lGL -lm -ldl -lpthread -lz -fopenmp

.PHONY: all transfer video
all: $(OUT)/sim2rom
transfer: $(OUT)/sim2rom
video: $(OUT)/sim2rom_video

build/retro/libquicknes.a:
	$(MAKE) -C ocean/retro library

$(OUT)/policy.o: $(SRC)/policy.c $(SRC)/policy.h $(SRC)/encoder_cpu.h $(SRC)/policy_shape.h src/puffercpu.c
	mkdir -p $(OUT)
	clang -O3 -std=c11 -c $< -o $@

$(OUT)/sim2rom: $(SRC)/sim2rom.cpp $(SIM_DEPS)
	mkdir -p $(OUT)
	clang++ $(SIM_FLAGS) $< $(SIM_LIBS) -o $@

$(OUT)/sim2rom_video: $(SRC)/sim2rom_video.cpp $(SIM_DEPS)
	mkdir -p $(OUT)
	clang++ $(SIM_FLAGS) $< $(SIM_LIBS) -o $@
