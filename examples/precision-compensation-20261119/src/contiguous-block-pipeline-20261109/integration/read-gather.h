#pragma once
#include "../../shard-column-io-opt-20261109/integration/read-plan.h"
#include <cstring>

namespace dynamic_tail {
struct GatherSlice { size_t source, destination; };
inline std::vector<std::vector<GatherSlice>> map_gather(const std::vector<ReadRange>& ranges, const std::vector<uint32_t>& columns, size_t stride, size_t header) {
    std::vector<std::vector<GatherSlice>> result(ranges.size()); size_t j=0;
    for(size_t i=0;i<columns.size();++i) {
        if (!stride || (i && columns[i]<=columns[i-1]) || size_t(columns[i])>(SIZE_MAX-header)/stride || i>SIZE_MAX/stride) throw std::invalid_argument("invalid gather mapping");
        size_t offset=header+size_t(columns[i])*stride;
        if(offset>SIZE_MAX-stride) throw std::invalid_argument("gather offset overflow");
        while(j<ranges.size() && (offset>ranges[j].base+ranges[j].length || stride>ranges[j].base+ranges[j].length-offset)) ++j;
        if(j==ranges.size() || offset<ranges[j].base) throw std::invalid_argument("gather column outside read range");
        result[j].push_back({offset-ranges[j].base,i*stride});
    }
    return result;
}
inline void gather_slices(uint8_t *destination,const uint8_t *source,size_t stride,const std::vector<GatherSlice>& slices) {
    for(const auto &s:slices) std::memcpy(destination+s.destination,source+s.source,stride);
}
}
