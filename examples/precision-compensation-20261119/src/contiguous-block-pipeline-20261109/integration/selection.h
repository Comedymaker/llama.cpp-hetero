#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
namespace shared_columns {
enum class Split { output, input };
struct Selection { std::vector<uint32_t> columns; };
// Sum double(x)^2 by column across the batch, then sum by aligned block.
inline Selection select(const float *x,size_t M,size_t K,size_t N,Split split,unsigned k=32) {
 if(!x||!M||M>128||!K||!N||K>UINT32_MAX||K>std::numeric_limits<size_t>::max()/M||N%32||K%32||k!=32||(split!=Split::input&&split!=Split::output))throw std::invalid_argument("invalid selection geometry");
 size_t shards=split==Split::input?32:1;if(K%shards||(K/shards)%32)throw std::invalid_argument("unaligned input shards");
 std::vector<double> score(K,0.0);for(size_t c=0;c<K;++c)for(size_t r=0;r<M;++r){double v=x[r*K+c];if(!std::isfinite(v))throw std::invalid_argument("nonfinite activation");score[c]+=v*v;}
 Selection out;size_t width=K/shards;
 for(size_t shard=0;shard<shards;++shard){size_t end=(shard+1)*width;for(size_t start=shard*width;start<end;start+=1024){size_t stop=std::min(start+size_t(1024),end);if((stop-start)%32||stop-start<32)throw std::invalid_argument("invalid window");size_t best=start;double best_score=-1;for(size_t block=start;block<stop;block+=32){double s=0;for(size_t c=block;c<block+32;++c)s+=score[c];if(s>best_score){best_score=s;best=block;}}for(size_t c=best;c<best+32;++c)out.columns.push_back(uint32_t(c));}}
 return out;
}
}
namespace correction_selection_test {
inline bool unit(){using namespace shared_columns;
 for(size_t M:{size_t(1),size_t(3),size_t(17)})for(size_t K:{size_t(4096),size_t(14336)})for(Split split:{Split::input,Split::output}){
  std::vector<float>x(M*K,0.f);auto a=select(x.data(),M,K,4096,split);size_t width=K/(split==Split::input?32:1),shards=K/width,i=0;
  for(size_t s=0;s<shards;++s)for(size_t w=s*width;w<(s+1)*width;w+=1024)for(size_t j=0;j<32;++j)if(i>=a.columns.size()||a.columns[i++]!=w+j)return false;
  if(i!=a.columns.size())return false;for(size_t r=0;r<M;++r){x[r*K+32]=2;x[r*K+64]=-2;}a=select(x.data(),M,K,4096,split);if(width>=96&&a.columns[0]!=32)return false;
  if(M>1&&width>=96){x[(M-1)*K+64]=3;a=select(x.data(),M,K,4096,split);if(a.columns[0]!=64)return false;}
 }
 std::vector<float>x(2*4096,0);x[0]=3;x[32]=2;x[4096+32]=3;if(select(x.data(),2,4096,4096,Split::output).columns[0]!=32)return false;
 try{x[0]=std::numeric_limits<float>::infinity();select(x.data(),2,4096,4096,Split::output);return false;}catch(const std::invalid_argument&){}return true;
}
}
