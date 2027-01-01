#include "timing.hpp"
#include <utility>
#include <vector>

int main() {
    auto check=[](bool ok){if(!ok)throw std::runtime_error("timing regression");};
    using Reading=std::pair<uint64_t,double>;
    std::vector<unsigned> probes;
    auto coarse=[&](unsigned n){
        probes.push_back(n);
        return Reading{n<16?0u:n*1000u,double(n)};
    };
    check(bench::calibrate(coarse,1024,100)==100);
    check(probes==std::vector<unsigned>({1,4,16,100}));

    // A zero in the middle of a run must not enter the sample array.
    unsigned calls=0;
    auto intermittent=[&](unsigned n){
        ++calls;
        return Reading{calls==2?0u:n*1000u,1};
    };
    std::vector<unsigned> counts;
    auto reset=[&]{counts.clear();};
    auto append=[&](Reading t,unsigned n){check(t.first>0);counts.push_back(n);};
    check(bench::collect(intermittent,4,8,3,16000,reset,append)==4);
    check(calls==5 && counts==std::vector<unsigned>({4,4,4,4}));

    reset();
    calls=0;
    auto repeated=[&](unsigned n){
        ++calls;
        return Reading{calls==2||calls==3?0u:n*1000u,1};
    };
    check(bench::collect(repeated,4,7,3,0,reset,append)==7);
    check(calls==6 && counts==std::vector<unsigned>({7,7,7}));

    auto stuck=[&](unsigned n){++calls;check(n<=8);return Reading{0,1};};
    calls=0;
    try { bench::calibrate(stuck,8,100);return 1; }
    catch(const bench::TimerResolutionError&){check(calls==6);}
    calls=0;
    try { bench::collect(stuck,8,8,3,0,reset,append);return 1; }
    catch(const bench::TimerResolutionError&){check(calls==6);}
}
