#include "timing.h"
#include <cassert>
int main(){IntervalRecorder t;t.record("generation","read",0,10,false,false);t.record("generation","read",5,15,false,false);t.record("generation","work",8,20);t.record("generation","work",25,30);assert(t.union_us("generation/read")==15);assert(t.union_us("generation/combined")==17);assert(IntervalRecorder::intersection_us({{0,15}},{{8,20},{25,30}})==7);assert(IntervalRecorder::intersection_us({{1,2}},{{2,3}})==0);assert(IntervalRecorder::intersection_us({},{{2,3}})==0);t.summary();}
