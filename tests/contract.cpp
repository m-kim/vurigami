#include <vurigami/vulkan.hpp>
#include <functional>
#include <iostream>
#include <stdexcept>

static void rejects(const std::function<void()>& call){
    try{call();}
    catch(const vurigami::Error& e){if(e.status==vurigami::Status::invalid_argument)return;throw;}
    throw std::runtime_error("invalid public API call accepted");
}
int main(){
    // These error paths must be usable before GPU discovery and initialization.
    rejects([]{vurigami::query(VK_NULL_HANDLE,VK_NULL_HANDLE);});
    rejects([]{vurigami::Context context(vurigami::AttachInfo{});});
    rejects([]{vurigami::Plan{}.info();});
    rejects([]{vurigami::Plan{}.bind({});});
    rejects([]{vurigami::Invocation{}.record(VK_NULL_HANDLE);});
    std::cout<<"PASS: public API rejects invalid discovery, attachment and empty objects without GPU access\n";
}
