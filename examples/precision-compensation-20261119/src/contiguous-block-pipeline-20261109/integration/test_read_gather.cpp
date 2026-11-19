#include "read-gather.h"
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
using namespace dynamic_tail;

static void check(const std::vector<uint32_t>& cols,size_t k,size_t stride,size_t gap) {
    const size_t header=4096, size=(header+k*stride+4095)&~size_t(4095);
    std::vector<uint8_t> file(size),result(cols.size()*stride),expected(result.size());
    for(size_t i=0;i<size;++i) file[i]=uint8_t((i*71+i/4096)%251);
    for(size_t i=0;i<cols.size();++i) std::memcpy(expected.data()+i*stride,file.data()+header+size_t(cols[i])*stride,stride);
    auto ranges=plan_reads(cols,k,stride,header,size,gap);auto slices=map_gather(ranges,cols,stride,header);
    std::vector<unsigned> written(cols.size());
    for(size_t j=0;j<ranges.size();++j) {
        auto r=ranges[j];assert(r.base%4096==0&&r.length%4096==0&&r.length<=1024*1024&&r.base+r.length<=size);
        std::vector<uint8_t> raw(file.begin()+r.base,file.begin()+r.base+r.length);
        for(auto s:slices[j]){assert(s.source+stride<=r.length&&s.destination%stride==0&&s.destination+stride<=result.size());++written[s.destination/stride];}
        gather_slices(result.data(),raw.data(),stride,slices[j]);
    }
    for(auto n:written) assert(n==1);
    assert(result==expected);
}
int main() {
    std::mt19937 rng(9471);
    for(size_t stride:{size_t(576),size_t(2304),size_t(8064),size_t(8192)}) for(int trial=0;trial<30;++trial) {
        std::vector<uint32_t> cols={0,4095};for(int i=0;i<62;++i)cols.push_back(rng()%4096);
        std::sort(cols.begin(),cols.end());cols.erase(std::unique(cols.begin(),cols.end()),cols.end());
        for(size_t gap:{size_t(0),size_t(16384),size_t(32768)})check(cols,4096,stride,gap);
    }
    check({},4,8192,32768);check({0,1,2,3},4,8192,32768);
    std::puts("PASS gather: exact bytes, disjoint destination slots, bounds and EOF");
}
