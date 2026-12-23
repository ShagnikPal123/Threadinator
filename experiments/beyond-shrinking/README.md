# Beyond shrinking: how to run it again
Results and limits: `../../research/beyond-shrinking.md`. Setup (PyTorch, llama.cpp build, texts, `lab.py`, `refine.cpp`) is the same as `../shrink-small/README.md`; put these files beside its `lab.py`.

    export LLAMA_LIB=.../build/bin REFINE=/tmp/librefine.so N=8 MIXFILE=qwen3-0.6b-small.gguf
    python skip.py prep q06.gguf text cache                                      # 0.6B at 8 bits, from ../shared-models (merge with llama-gguf-split)
    python skip.py run q06.gguf text2 cache out.jsonl Q4_K:1:1 Q3_K:1:1 MIX:1:1 Q4_K:.75:1:u Q4_K:.75:8:u
    python exit.py q06.gguf text
    python gen.py gen.json        # needs llama-server with Qwen3-4B on port 9955
    python helper.py score q06.gguf gen.json help.npz                             # then skeptic-check/roll2.py and replay2.py (paths inside are /tmp)

`base:share read:words at once:rule`, rule u = same share of every table. For the 4B model use `skip_4b.py` and `lab_4b.py`. In `results-4b.jsonl`, base "orig" means "the file given": row 1 is the 3-bit file (3.44 bits), rows 2 to 6 the 4-bit file (4.53 bits), row 7 the 8-bit file everything is compared with.
A processor with AMX runs this about 17 times faster than one without. `helper.py replay` has a known mistake, see its first line.
