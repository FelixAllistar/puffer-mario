# Video tools. Run from the repository root after ./setup.sh: make -f video/Makefile
OUT := build/video
CPU := build/mario_sim/runtime/logic_cpu.a
POLICY := build/mario_sim/fpg/policy.o
$(OUT)/ghost_capture: video/ghost_capture.cpp $(wildcard ocean/mario_sim/*.h) $(POLICY) $(CPU) build/retro/libquicknes.a
	mkdir -p $(OUT)
	clang++ -O2 -std=c++17 -Iocean/mario_sim -Isrc -Iraylib-5.5_linux_amd64/include -Iocean/retro/nes_emu $< $(POLICY) $(CPU) build/retro/libquicknes.a raylib-5.5_linux_amd64/lib/libraylib.a -lGL -lm -ldl -lpthread -lz -fopenmp -o $@
