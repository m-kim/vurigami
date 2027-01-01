#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace bench {
struct TimerResolutionError : std::runtime_error {
    TimerResolutionError():std::runtime_error("Timer returned zero repeatedly for completed batches"){}
};

// Probe progressively instead of encoding the maximum number of dispatches
// when the clock cannot resolve one invocation.
template<class Measure>
unsigned calibrate(Measure measure, unsigned maximum, double target_us) {
    unsigned count=1;
    auto estimate=[&](uint64_t ns){
        return unsigned(std::clamp(std::ceil(target_us*1000.0*count/ns),1.0,double(maximum)));
    };
    for(unsigned attempt=0;attempt<6;attempt++){
        auto pilot=measure(count);
        if(pilot.first){
            count=estimate(pilot.first);
            auto calibration=measure(count);
            if(calibration.first)return estimate(calibration.first);
            return count; // Retry at this batch size before increasing it.
        }
        if(pilot.second<target_us)count=std::min(maximum,count*4);
    }
    throw TimerResolutionError();
}

// Never include an unresolved batch in the duration or report. If the batch
// size changes, discard earlier samples so every window uses one denominator.
template<class Measure, class Reset, class Append>
unsigned collect(Measure measure, unsigned count, unsigned maximum, unsigned rounds,
                 uint64_t minimum_ns, Reset reset, Append append) {
    unsigned accepted=0,zeros=0;
    uint64_t total=0;
    while(accepted<rounds || total<minimum_ns){
        if(accepted==64)throw std::runtime_error("minimum duration not reached within 64 batches");
        auto t=measure(count);
        if(!t.first){
            if(++zeros>=6)throw TimerResolutionError();
            if(zeros%2==0 && count<maximum){
                count=std::min(maximum,count*2);
                accepted=0;
                total=0;
                reset();
            }
            continue;
        }
        append(t,count);
        total+=t.first;
        ++accepted;
    }
    return count;
}
}
