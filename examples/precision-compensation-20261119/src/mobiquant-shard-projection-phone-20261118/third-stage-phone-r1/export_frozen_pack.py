"""Byte-exact HMX tile packing of the frozen AutoRound V2 exports."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

NAMES=("attn_q","attn_k","attn_v","attn_output","ffn_gate","ffn_up","ffn_down")
PROJS=("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj")


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):
            h.update(b)
    return h.hexdigest()


def td(t):
    return hashlib.sha256(memoryview(t.cpu().contiguous().view(torch.uint8).numpy())).hexdigest()


def pack(x,ri,ki,rv,kv):
    n,k=len(ri),len(ki)
    phys=x[ri[:,None],ki[None,:]]
    phys[~rv,:]=0
    phys[:,~kv]=0
    t=phys.reshape(n//32,32,k//32,32).transpose(0,2,1,3)
    u=(t[...,::4]|(t[...,1::4]<<2)|(t[...,2::4]<<4)|(t[...,3::4]<<6)).swapaxes(-1,-2)
    return np.ascontiguousarray(u.reshape(n//32,k//32,256))


def remap(proj,n,k):
    ri,ki=np.arange(n),np.arange(k)
    rv,kv=np.ones(n,bool),np.ones(k,bool)
    if proj in ("q_proj","k_proj"):
        ri=ri.reshape(32,2,64).swapaxes(1,2).reshape(n)
    if proj in ("gate_proj","up_proj"):
        p=np.arange(11264)
        rv=p%352<344
        ri=p//352*344+np.minimum(p%352,343)
    if proj=="down_proj":
        p=np.arange(11264)
        kv=p%352<344
        ki=p//352*344+np.minimum(p%352,343)
    return ri,ki,rv,kv


def save(path,header,data,**info):
    with path.open("xb") as f:
        f.write(header.ljust(4096,b"\0"))
        np.ascontiguousarray(data).tofile(f)
    assert path.stat().st_size==4096+data.nbytes
    return dict(file=path.name,actual_bytes=path.stat().st_size,sha256=sha(path),**info)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--l8",action="store_true")
    a=p.parse_args()
    root=a.run.parent
    ck=a.run/"full-run-r1"
    assert a.run.name=="autoround-v2-projection-router3-avg3-s2-20261118"
    ppl=json.loads((a.run/"ppl-r1/complete.json").read_text())
    assert ppl["target_bits"]==3.0 and ppl["residual_divisors"]==[2,4,8] and sha(ck/"router_parameters.pth")==ppl["router_sha256"]
    q2=root/"autoround-v2-7b-g32-q24-20261117-r3/runs/q2g32/qdq-model"
    index=json.loads((q2/"model.safetensors.index.json").read_text())["weight_map"]
    torch.set_num_threads(6)
    router=torch.load(ck/"router_parameters.pth",map_location="cpu",weights_only=True,mmap=True)
    assert set(router)==set(range(8,32))
    a.out.mkdir()
    records={sub:[] for sub in ("base","residual","gates")}
    for sub in records:(a.out/sub).mkdir()
    for l in (range(8,9) if a.l8 else range(8,32)):
        folder=ck/"frozen-source"
        original=torch.load(folder/f"layer{l}.pt",map_location="cpu",weights_only=True,mmap=True)
        proof=json.loads((folder/f"layer{l}-before.json").read_text())["projections"]
        assert set(original)==set(proof) and len(original)==7
        for pi,(tag,proj) in enumerate(zip(NAMES,PROJS)):
            key=("self_attn" if pi<4 else "mlp")+"."+proj
            d=original[key]
            n,k=d["shape"]
            stem=f"blk.{l}.{tag}.weight"
            signed=d["group_scales"]
            weight_key=proof[key]["weight_key"]
            with safe_open(str(q2/index[weight_key]),framework="pt",device="cpu") as f:
                weight=f.get_tensor(weight_key)
            assert td(weight)==proof[key]["saved_q2_sha256"] and td(signed)==proof[key]["saved_scale_sha256"]
            scale=signed.reshape(n,k//32).numpy()
            base=d["base_codes"].numpy().reshape(n,k)
            assert np.array_equal((base.astype(np.float32).reshape(-1,32)*scale.astype(np.float32).reshape(-1,1)).astype(np.float16).reshape(n,k),weight.numpy())
            assert base.min()>=-2 and base.max()<=1
            ri,ki,rv,kv=remap(proj,n,k)
            nr,kr=len(ri),len(ki)
            down=proj=="down_proj"
            col=proj in ("down_proj","o_proj")
            nt,kt=nr//32,kr//32
            payload=pack((base+2).astype(np.uint8),ri,ki,rv,kv)
            # Padding base code is irrelevant: invalid rows/cols are zeroed at decode.
            stride=384 if down else 320
            data=np.empty((nt,kt,stride),np.uint8)
            data[:,:,:256]=payload
            for j,ipos in enumerate((0,31) if down else (0,)):
                s=scale[ri[:,None],(ki.reshape(kt,32)[:,ipos]//32)[None,:]].copy()
                s[~rv,:]=0
                raw=np.ascontiguousarray(s.reshape(nt,32,kt).transpose(0,2,1)).view(np.uint8)
                data[:,:,256+j*64:320+j*64]=raw
            br=save(a.out/"base"/(stem+".arq2"),struct.pack("<8sIIIIQQQ",b"ARQ2G1\0\0",1,2,32,stride,kr,nr,data.nbytes),data,
                    layer=l,projection=proj,n_physical=nr,k_physical=kr)
            records["base"].append(br)
            assert d["divisors"]==[2,4,8] and len(d["residual_codes"])==3
            for j,c in enumerate(d["residual_codes"],1):
                assert c.dtype==torch.uint8 and int(c.max())<=3
                ds=signed.float().abs().reshape(-1,1)/(2**j)
                delta=torch.where(ds==0,0.,ds*(c.float()-1.5)).half().reshape(n,k)
                assert td(delta)==proof[key]["frozen_endpoints"][f"frozen_inc{j}"]
                plane=pack(c.numpy().reshape(n,k),ri,ki,rv,kv)
                if col: plane=plane.reshape(nt,32,kt//32,256).swapaxes(0,1)
                else: plane=plane.reshape(32,nt//32,kt,256)
                r=save(a.out/"residual"/f"{stem}.stage{j}.ar2r",
                       struct.pack("<8sIIIIIQQQ",b"AR2R1\0\0\0",1,2,32,256,j,kr,nr,plane.nbytes),plane,
                       layer=l,projection=proj,stage=j,base_sha256=br["sha256"])
                records["residual"].append(r)
            g=router[l]
            a0=g[key+".Mask_Router.router.0.weight"].float()
            a1=g[key+".Mask_Router.router.1.weight"].float()
            assert a0.shape==(2048,4096) and a1.shape==(96,2048)
            path=a.out/"gates"/f"layer{l}.{tag}.gatefp32"
            with path.open("xb") as f:
                f.write(struct.pack("<8sIIIIff",b"ZXGATE3\0",1,l,4096,96,0.,0.))
                (a1@a0).numpy().astype("<f4").tofile(f)
            records["gates"].append(dict(file=path.name,sha256=sha(path),layer=l,projection=proj))
            print("PACKED",l,tag,flush=True)
    for sub,files in records.items():
        (a.out/sub/"manifest.json").write_text(json.dumps(dict(training_run=str(a.run),target_bits=3.0,
            router_sha256=ppl["router_sha256"],files=files),indent=2)+"\n")
    print("COMPLETE_FROZEN3_PACK",len(records["base"]),flush=True)


if __name__=="__main__":
    main()
