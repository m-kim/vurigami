#include <origami/vulkan.hpp>
#include <iostream>
int main(){
    try{origami::query(VK_NULL_HANDLE,VK_NULL_HANDLE);}
    catch(const origami::Error& e){
        if(e.status==origami::Status::invalid_argument){std::cout<<"PASS installed consumer links and calls public API\n";return 0;}
    }
    return 1;
}
