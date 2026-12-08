# QuickNES core as a static library (the real-game reference that Mario training and evals check against).
# Run from ocean/retro: make library
ROOT := ../..
BUILD := $(ROOT)/build/retro
CXX := clang++
CXXFLAGS ?= -O2 -g -march=native -std=c++17
CXXFLAGS += -DRETRO_OBS_SCALE=4
CORE := $(wildcard nes_emu/*.cpp)
OBJECTS := $(patsubst nes_emu/%.cpp,$(BUILD)/%.o,$(CORE))
LIB := $(BUILD)/libquicknes.a
.PHONY: library
library: $(LIB)
$(BUILD)/%.o: nes_emu/%.cpp
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -MMD -MP -Ines_emu -c $< -o $@
$(LIB): $(OBJECTS)
	ar rcs $@ $^
-include $(OBJECTS:.o=.d)
