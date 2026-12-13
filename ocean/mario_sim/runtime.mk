# Recompiled SMB1 CPU runtime and level-start bank builder. Run from repository root:
#   make -f ocean/mario_sim/runtime.mk -j$(nproc) cpu bank-builder
RUNTIME_DIR ?= build/mario_sim/runtime
RUNTIME_SRC := ocean/mario_sim
CPU_OPT ?= -O3 -march=native
INCLUDES := -I$(RUNTIME_DIR) -I$(RUNTIME_SRC)
GENERATOR := $(RUNTIME_SRC)/generate_runtime.py $(RUNTIME_SRC)/generate_logic.py
GEN_INPUTS := ocean/retro/roms/smb1_ntsc.nes build/mario_sim/reference/smbdis_complete.asm

$(RUNTIME_DIR)/sources.mk: $(GENERATOR) $(GEN_INPUTS)
	mkdir -p $(RUNTIME_DIR)
	python3 $(RUNTIME_SRC)/generate_runtime.py $(GEN_INPUTS) $(RUNTIME_DIR)
include $(RUNTIME_DIR)/sources.mk

CPU_OBJECTS := $(addprefix $(RUNTIME_DIR)/cpu/,$(RUNTIME_GENERATED:.cpp=.o))
.PHONY: all cpu bank-builder
.DEFAULT_GOAL := cpu
all: cpu bank-builder
cpu: $(RUNTIME_DIR)/logic_cpu.a $(RUNTIME_DIR)/verify_cpu
bank-builder: $(RUNTIME_DIR)/build_bank

$(RUNTIME_DIR)/cpu/%.o: $(RUNTIME_DIR)/%.cpp $(RUNTIME_DIR)/generated_logic.h $(RUNTIME_SRC)/logic.h $(RUNTIME_SRC)/runtime_registers.h $(RUNTIME_SRC)/runtime_poll.h
	mkdir -p $(@D)
	clang++ $(CPU_OPT) -std=c++17 $(INCLUDES) -c $< -o $@
$(RUNTIME_DIR)/cpu/logic_cpu.o: $(RUNTIME_SRC)/logic_cpu.cpp $(RUNTIME_DIR)/generated_logic.h $(RUNTIME_SRC)/logic.h
	mkdir -p $(@D)
	clang++ $(CPU_OPT) -std=c++17 $(INCLUDES) -c $< -o $@
$(RUNTIME_DIR)/logic_cpu.a: $(CPU_OBJECTS) $(RUNTIME_DIR)/cpu/logic_cpu.o
	ar rcs $@ $^
$(RUNTIME_DIR)/verify_cpu: $(RUNTIME_SRC)/verify_runtime_cpu.cpp $(RUNTIME_SRC)/trace.h $(RUNTIME_DIR)/logic_cpu.a
	clang++ $(CPU_OPT) -std=c++17 $(INCLUDES) $< $(RUNTIME_DIR)/logic_cpu.a -o $@
$(RUNTIME_DIR)/build_bank: $(RUNTIME_SRC)/build_runtime_bank.cpp $(RUNTIME_SRC)/bank.h $(RUNTIME_SRC)/generator.h $(RUNTIME_SRC)/reference_sources.h $(RUNTIME_DIR)/logic_cpu.a build/retro/libquicknes.a
	clang++ -O2 -std=c++17 $(INCLUDES) -Isrc -Iraylib-5.5_linux_amd64/include -Iocean/retro/nes_emu $< $(RUNTIME_DIR)/logic_cpu.a build/retro/libquicknes.a raylib-5.5_linux_amd64/lib/libraylib.a -Wl,--allow-shlib-undefined -lGL -lm -ldl -lpthread -lz -fopenmp -o $@
build/retro/libquicknes.a:
	$(MAKE) -C ocean/retro library
