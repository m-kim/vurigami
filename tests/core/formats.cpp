#include <vurigami/core/layouts.hpp>
#include <set>
#include <stdexcept>

using namespace vurigami_layouts;
static void check(bool value) {
    if(!value)throw std::runtime_error("invalid format catalogue or plan");
}

int main(){
    using O=Orientation;
    std::set<std::string> ids;
    for(auto type:{InputType::FP16,InputType::BF16}) {
        for(auto o:{O::TN,O::NT,O::NN,O::TT}) {
            const bool ta=o==O::TN||o==O::TT, tb=o==O::NT||o==O::TT;
            Problem p{192,32,576,ta?576u:192u,tb?32u:576u,200,o,type};
            const auto catalog=kernels(o,type);
            check(catalog.size()==(cooperative(o,type)?23:9));
            for(const auto& k:catalog)check(ids.insert(k.id).second);
            auto plans=enumerate(p);
            check(!plans.empty());
            for(auto& plan:plans) {
                check(ids.count(plan.kernel.id) && std::isfinite(score(p,plan,false)));
                if(!cooperative(o,type))check(score(p,plan,true)==portable_score(plan,true));
            }
            check(p.a_elements()==192*576 && p.b_elements()==32*576);
            check(!portable_plans(p).empty());
            auto invalid=p; invalid.lda-=8; check(portable_plans(invalid).empty());
            invalid=p; invalid.ldb-=8; check(portable_plans(invalid).empty());
            invalid=p; invalid.ldc=p.m-1; check(portable_plans(invalid).empty());
            invalid=p; invalid.input_type=InputType(5); check(portable_plans(invalid).empty());
            invalid=p; invalid.orientation=Orientation(5); check(portable_plans(invalid).empty());
            invalid=p; invalid.lda=UINT32_MAX-7; check(portable_plans(invalid).empty());
        }
    }
}
