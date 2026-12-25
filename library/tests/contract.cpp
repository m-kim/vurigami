#include <origami/vulkan.hpp>
#include <functional>
#include <iostream>
#include <stdexcept>

static void rejects(const std::function<void()>& call){
    try{call();}
    catch(const origami::Error& e){if(e.status==origami::Status::invalid_argument)return;throw;}
    throw std::runtime_error("invalid public API call accepted");
}
int main(){
    // These error paths must be usable before GPU discovery and initialization.
    rejects([]{origami::query(VK_NULL_HANDLE,VK_NULL_HANDLE);});
    rejects([]{origami::Context context(origami::AttachInfo{});});
    rejects([]{origami::Plan{}.info();});
    rejects([]{origami::Plan{}.bind({});});
    rejects([]{origami::Invocation{}.record(VK_NULL_HANDLE);});
    std::cout<<"PASS: public API rejects invalid discovery, attachment and empty objects without GPU access\n";
}
