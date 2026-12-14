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

# ./build.sh --pgo-gen then ./build.sh --pgo-use. Keep instrumented and
# optimized objects separate so a plain build always uses the original archive.
CPU_DIR := $(RUNTIME_DIR)/cpu
LIB_DIR := $(RUNTIME_DIR)
PGO_DIR := $(RUNTIME_DIR)/pgo
PROFILE := $(PGO_DIR)/logic.profdata
PROFDATA ?= $(shell clang++ -print-prog-name=llvm-profdata)
ifneq ($(PGO),)
LIB_DIR := $(PGO_DIR)/$(PGO)
CPU_DIR := $(LIB_DIR)/cpu
ifeq ($(PGO),gen)
CPU_OPT += -fprofile-generate
else ifeq ($(PGO),use)
CPU_OPT += -fprofile-use=$(PROFILE)
PROFILE_DEP := $(PROFILE)
else
$(error PGO must be gen or use)
endif
endif

CPU_OBJECTS := $(addprefix $(CPU_DIR)/,$(RUNTIME_GENERATED:.cpp=.o))
.PHONY: all cpu bank-builder
.DEFAULT_GOAL := cpu
all: cpu bank-builder
cpu: $(LIB_DIR)/logic_cpu.a $(LIB_DIR)/verify_cpu
bank-builder: $(RUNTIME_DIR)/build_bank

$(CPU_DIR)/%.o: $(RUNTIME_DIR)/%.cpp $(PROFILE_DEP) $(RUNTIME_DIR)/generated_logic.h $(RUNTIME_SRC)/logic.h $(RUNTIME_SRC)/runtime_registers.h $(RUNTIME_SRC)/runtime_poll.h
	mkdir -p $(@D)
	clang++ $(CPU_OPT) -std=c++17 $(INCLUDES) -c $< -o $@
$(CPU_DIR)/logic_cpu.o: $(RUNTIME_SRC)/logic_cpu.cpp $(PROFILE_DEP) $(RUNTIME_DIR)/generated_logic.h $(RUNTIME_SRC)/logic.h
	mkdir -p $(@D)
	clang++ $(CPU_OPT) -std=c++17 $(INCLUDES) -c $< -o $@
$(LIB_DIR)/logic_cpu.a: $(CPU_OBJECTS) $(CPU_DIR)/logic_cpu.o
	ar rcs $@ $^
$(LIB_DIR)/verify_cpu: $(RUNTIME_SRC)/verify_runtime_cpu.cpp $(RUNTIME_SRC)/trace.h $(LIB_DIR)/logic_cpu.a
	clang++ $(CPU_OPT) -std=c++17 $(INCLUDES) $< $(LIB_DIR)/logic_cpu.a -o $@
$(RUNTIME_DIR)/build_bank: $(RUNTIME_SRC)/build_runtime_bank.cpp $(RUNTIME_SRC)/bank.h $(RUNTIME_SRC)/generator.h $(RUNTIME_SRC)/reference_sources.h $(LIB_DIR)/logic_cpu.a build/retro/libquicknes.a
	clang++ -O2 -std=c++17 $(INCLUDES) -Isrc -Iraylib-5.5_linux_amd64/include -Iocean/retro/nes_emu $< $(LIB_DIR)/logic_cpu.a build/retro/libquicknes.a raylib-5.5_linux_amd64/lib/libraylib.a -Wl,--allow-shlib-undefined -lGL -lm -ldl -lpthread -lz -fopenmp -o $@
build/retro/libquicknes.a:
	$(MAKE) -C ocean/retro library

$(LIB_DIR)/profile_runtime: $(RUNTIME_SRC)/profile_runtime.cpp $(LIB_DIR)/logic_cpu.a $(RUNTIME_SRC)/bank_io.h $(RUNTIME_SRC)/task.h
	clang++ $(CPU_OPT) -std=c++17 $(INCLUDES) $< $(LIB_DIR)/logic_cpu.a -o $@

.PHONY: pgo-gen pgo-use
pgo-gen:
	$(MAKE) -f $(RUNTIME_SRC)/runtime.mk PGO=gen $(PGO_DIR)/gen/profile_runtime
	LLVM_PROFILE_FILE=$(PGO_DIR)/logic.profraw $(PGO_DIR)/gen/profile_runtime $(RUNTIME_DIR)/generated/bank.bin >/dev/null
	$(PROFDATA) merge $(PGO_DIR)/logic.profraw -o $(PROFILE)

pgo-use: $(RUNTIME_DIR)/profile_runtime
	$(MAKE) -f $(RUNTIME_SRC)/runtime.mk PGO=use $(PGO_DIR)/use/profile_runtime
	$(RUNTIME_DIR)/profile_runtime $(RUNTIME_DIR)/generated/bank.bin >$(PGO_DIR)/reference.bin
	$(PGO_DIR)/use/profile_runtime $(RUNTIME_DIR)/generated/bank.bin >$(PGO_DIR)/optimized.bin
	cmp $(PGO_DIR)/reference.bin $(PGO_DIR)/optimized.bin
	rm $(PGO_DIR)/reference.bin $(PGO_DIR)/optimized.bin
