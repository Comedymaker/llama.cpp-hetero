"""Host-side FIFO/plane planning model; not a substitute for Hexagon tests."""
import random
import unittest

ABSENT = 0xffffffff


def metadata(k, n, first, count, mapping):
    kt_count=k//32
    out=[]
    for tile in range(first, first+count):
        kt,nt=tile%kt_count,tile//kt_count
        stage=0 if mapping[tile]==ABSENT else mapping[tile]&127
        vr=24 if n==11264 and nt%11==10 else 32
        vk=24 if k==11264 and kt%11==10 else 32
        phys=kt*32
        cut=32-((phys//352*344+phys%352)%32) if k==11264 else 32
        out.append((stage,vr,vk,cut))
    return out


def phase_cuts(k, first, count):
    kt_count=k//32;kt=first%kt_count;phase=kt%11
    cut=32-(((kt//11)*24)&31) if k==11264 else 32
    out=[]
    for _ in range(count):
        out.append(cut);kt+=1
        if kt==kt_count:kt=0;phase=0;cut=32
        else:
            phase+=1
            if phase==11:
                phase=0
                if k==11264:cut=8 if cut==32 else cut+8
    return out


def group_runs(mapping, first, count, level):
    result=[]; i=0
    while i<count:
        entry=mapping[first+i]
        if entry==ABSENT or (entry&127)<level:
            i+=1; continue
        stage=entry&127; off=entry&~127; stride=stage*256; run=1
        while i+run<count:
            nxt=mapping[first+i+run]
            if nxt==ABSENT or (nxt&127)!=stage or (nxt&~127)!=off+run*stride:break
            run+=1
        result.append((i,off+(level-1)*256,stride,run)); i+=run
    return result


class FIFO:
    def __init__(self,capacity):
        self.capacity=capacity;self.q=[];self.chunks=[];self.pops=[]
    def push_chunk(self,tag,descriptors):
        assert len(self.chunks)<2
        state=[tag,0];self.chunks.append(state)
        for descriptor in descriptors:
            while len(self.q)>=self.capacity:self.retire_one()
            self.q.append((tag,descriptor));state[1]+=1
    def retire_one(self):
        if not self.q:raise AssertionError('no tracked DMA to retire')
        tag,descriptor=self.q.pop(0)
        state=next(s for s in self.chunks if s[1])
        assert state[0]==tag
        state[1]-=1;self.pops.append((tag,descriptor))
    def pop_chunk(self):
        tag=self.chunks[0][0]
        while self.chunks[0][1]:self.retire_one()
        self.chunks.pop(0)
        return tag


class TestPlan(unittest.TestCase):
    def test_grouping_and_no_stage_zero_reads(self):
        rng=random.Random(13)
        for _ in range(100):
            stages=[rng.randrange(3) for _ in range(240)]
            mapping=[];off=4096
            for stage in stages:
                mapping.append((off|stage) if stage else ABSENT)
                off+=stage*256
            for level in (1,2):
                actual=[]
                for start,src,stride,count in group_runs(mapping,0,len(mapping),level):
                    actual.extend((start+j,src+j*stride) for j in range(count))
                expected=[(i,(entry&~127)+(level-1)*256) for i,entry in enumerate(mapping)
                          if entry!=ABSENT and (entry&127)>=level]
                self.assertEqual(actual,expected)

    def test_metadata_edges_and_cuts(self):
        for k,n in ((4096,4096),(4096,11264),(11264,4096)):
            kt=k//32; total=kt*(n//32); mp=[ABSENT]*total
            for first in (0,10,11,kt-1,kt, min(total-1,kt*10+10)):
                got=metadata(k,n,first,1,mp)[0]; x=first%kt;y=first//kt
                self.assertEqual(got[1],24 if n==11264 and y%11==10 else 32)
                self.assertEqual(got[2],24 if k==11264 and x%11==10 else 32)
                self.assertEqual(got[3],32-(((x*32)//352*344+(x*32)%352)%32) if k==11264 else 32)

    def test_bounded_fifo_two_slots(self):
        for capacity in (1,2,3,7):
            for sizes in ((2,3,4),(7,1,8),(1,1,1)):
                f=FIFO(capacity); f.push_chunk(0,range(sizes[0]));f.push_chunk(1,range(sizes[1]))
                self.assertEqual(f.pop_chunk(),0);f.push_chunk(2,range(sizes[2]))
                self.assertEqual(f.pop_chunk(),1);self.assertEqual(f.pop_chunk(),2)
                self.assertFalse(f.q)
                self.assertEqual([x[0] for x in f.pops],[0]*sizes[0]+[1]*sizes[1]+[2]*sizes[2])

    def test_phase_cuts_all_starts_and_k_wraps(self):
        for k in (4096,11264):
            kt=k//32; mapping=[ABSENT]*(kt*4)
            for first in range(kt*2):
                for count in (1,2,11,17,kt+1):
                    self.assertEqual(phase_cuts(k,first,count),
                                     [x[3] for x in metadata(k,4096,first,count,mapping)])


if __name__=='__main__': unittest.main()
