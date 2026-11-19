#include "llama.h"
#include "llama-ext.h"
#include "verified-private-api.h"
#include "dynamic-callback.h"
#include "bundle-unit.h"
// The bundle probe includes count-one comparisons and all bundle widths.
static bool correction_runner_unit(){return correction_bundle_unit();}
static std::unique_ptr<DynamicTailCallback> dynamic_callback;
static bool dynamic_generation_phase=false;
#include <algorithm>
#include <map>
#include "slot-pool.h"
#include <dlfcn.h>
using split_begin_fn = int (*)(int);
using split_end_fn = int (*)(int,int);
static bool split_enabled() { const char *v=std::getenv("STAGED_SPLIT"); return v && !std::strcmp(v,"1"); }
static int split_begin(int layer) { auto f=(split_begin_fn)dlsym(RTLD_DEFAULT,"staged_begin_layer"); return f?f(layer):-1; }
static int split_end(int layer,int ok) { auto f=(split_end_fn)dlsym(RTLD_DEFAULT,"staged_end_layer"); return f?f(layer,ok):-1; }
static int split_finish(int layer,int copy) { auto f=(split_end_fn)dlsym(RTLD_DEFAULT,"staged_finish_layer"); return f?f(layer,copy):-1; }
static std::map<llama_context*,int> slots;
static unsigned next_slot=0;
static bool prepare_layer(llama_context *ctx){int slot=next_slot++%2;slots[ctx]=slot;slot_pool::scope scope(slot);return llama_prepare_layer_weights_direct(ctx);}
static int decode_layer(llama_context *ctx,llama_batch batch){
 auto it=slots.find(ctx);slot_pool::scope scope(it==slots.end()?-1:it->second);const uint64_t before=dynamic_callback?dynamic_callback->calls:0;const uint64_t before_gemms=dynamic_callback?dynamic_callback->gemms:0;const uint64_t before_selected=dynamic_callback?dynamic_callback->selected:0;const uint64_t before_bytes=dynamic_callback?dynamic_callback->io.stats().request_bytes:0;const int64_t begin=ggml_time_us();const int rc=llama_decode(ctx,batch);const int64_t end=ggml_time_us();
 if(batch.embd){timing.record(dynamic_generation_phase?"generation":"prompt","tail_wall",begin,end,false,false);if(dynamic_callback&&dynamic_generation_phase&&rc==0&&dynamic_callback->enabled){const uint64_t g=dynamic_callback->gemms-before_gemms,c=dynamic_callback->selected-before_selected,b=dynamic_callback->io.stats().request_bytes-before_bytes;if(g!=1008||c!=64512||b!=173408256){std::fprintf(stderr,"dynamic round coverage FAIL gemms=%llu columns=%llu logical-bytes=%llu\n",(unsigned long long)g,(unsigned long long)c,(unsigned long long)b);return -4;}}if(dynamic_callback&&dynamic_generation_phase&&rc==0&&dynamic_callback->calls-before!=168){std::fprintf(stderr,"dynamic projection coverage FAIL expected=168 got=%llu\n",(unsigned long long)(dynamic_callback->calls-before));return -3;}}
 return dynamic_callback&&dynamic_callback->failed?-2:rc;
}
#define llama_prepare_layer_weights_direct prepare_layer
#define llama_decode decode_layer
static FILE *fixed_tree=nullptr;
static bool fixed_replay=false;
static bool fixed_open() {
    const char *r=std::getenv("ZX_FIXED_REPLAY"), *w=std::getenv("ZX_FIXED_RECORD");
    if (!r && !w) return true;
    if ((r && w) || std::getenv("G35_RECORD") || std::getenv("G35_REPLAY")) return false;
    fixed_replay=r!=nullptr;
    fixed_tree=std::fopen(r?r:w,r?"r":"w");
    return fixed_tree!=nullptr;
}
#define main original_layerskip_main
#include "queue.cpp"
#undef main
int main(int argc,char **argv){if(argc==2&&!std::strcmp(argv[1],"--correction-bundle-unit"))return correction_bundle_unit()?0:1;if(argc==2&&!std::strcmp(argv[1],"--correction-runner-unit"))return correction_runner_unit()?0:1;if(argc==2&&!std::strcmp(argv[1],"--correction-selection-unit")){if(!correction_selection_test::unit())return 1;std::fprintf(stderr,"PASS aligned-block batch-shared selection, ties and geometry\n");return 0;}if(argc==2&&!std::strcmp(argv[1],"--correction-host-unit"))return correction_host::unit()?0:1;if(argc==2&&!std::strcmp(argv[1],"--batch-unit")){if(!batch_gain_unit_tests())return 1;if(planned_initial().enabled){gain_tree_cost c{{},1000.,.1,1.};if(c.estimate(12,3)!=planned_initial().verification(12))return 1;c.observe(12,3,900.);c.observe(12,3,800.);if(std::abs(c.estimate(12,3)-880.)>1e-6)return 1;double expected=880.+planned_initial().verification(13)-planned_initial().verification(12);if(std::abs(c.estimate(13,3)-expected)>1e-6)return 1;}return 0;}if(!fixed_open())return 2;int rc=original_layerskip_main(argc,argv);if(fixed_tree&&std::fclose(fixed_tree))rc=2;if(dynamic_callback)dynamic_callback->summary();dynamic_callback.reset();return rc;}
