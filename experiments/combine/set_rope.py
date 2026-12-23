"""Set the position-encoding base in a GGUF, because Qwen2.5-Math uses 10,000 and the others 1,000,000. usage: set_rope.py FILE VALUE"""
import sys,gguf
r=gguf.GGUFReader(sys.argv[1],"r+"); f=r.get_field("qwen2.rope.freq_base"); o=float(f.parts[f.data[0]][0]); f.parts[f.data[0]][0]=float(sys.argv[2]); r.data.flush(); print(sys.argv[1],o,"->",float(f.parts[f.data[0]][0]))
