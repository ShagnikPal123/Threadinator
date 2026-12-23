"""Fetch one GGUF model published by Docker (docker.io/ai/...) with checksum check. usage: pull.py repo tag out"""
import json,sys,urllib.request,hashlib,os
repo,tag,out=sys.argv[1:]
tok=json.load(urllib.request.urlopen(f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"))["token"]
class R(urllib.request.HTTPRedirectHandler):
    def redirect_request(s,*a):
        n=super().redirect_request(*a); n.headers.pop("Authorization",None); return n
op=urllib.request.build_opener(R)
def get(p,acc="*/*"): return op.open(urllib.request.Request(f"https://registry-1.docker.io/v2/{repo}/{p}",headers={"Authorization":"Bearer "+tok,"Accept":acc}))
m=json.load(get(f"manifests/{tag}","application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.index.v1+json"))
print(json.dumps(m)[:1500])
print(json.load(get("blobs/"+m["config"]["digest"])))
l=max(m["layers"],key=lambda x:x["size"]); assert l["size"]<1e10,l
h=hashlib.sha256(); r=get("blobs/"+l["digest"])
with open(out+".part","wb") as f:
    while b:=r.read(1<<22): f.write(b); h.update(b)
assert "sha256:"+h.hexdigest()==l["digest"]; os.replace(out+".part",out); print("ok",out,l["size"],l["digest"])
