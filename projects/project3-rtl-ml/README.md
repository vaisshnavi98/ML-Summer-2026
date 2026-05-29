# Project 3: ML-Assisted RTL Bug Detection
### Do this in October–November | Target: Apple CPU Verification ML Tool Engineer

## Why This Is Your Secret Weapon
Apple's CPU Verification ML Tool Engineer role needs:
- Computer architecture ✓ (ECE background)
- RTL / Verilog / SystemVerilog ✓ (ECE courses)
- Machine learning ✓ (50-day plan)

Almost no candidates have all three. You will.

## Goal
Train a classifier on RISC-V simulation traces to predict whether a given
test will achieve functional coverage — enabling ML-guided test generation.

## Reference Design
- RTL: https://github.com/YosysHQ/picorv32 (open-source RISC-V)
- Simulator: Verilator (free, open source)
- Reference paper: Search arXiv for "ML coverage directed test generation"

## High-Level Plan
- Week 1: Verilator + picorv32 setup, generate simulation VCD traces
- Week 2: Feature extraction from waveforms (signal toggles, FSM states)
- Week 3: Train binary classifier (will this test hit uncovered RTL lines?)
- Week 4: Report + slides

Full day-by-day plan coming after you complete Project 2 in August.
