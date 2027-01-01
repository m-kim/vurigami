#include <vurigami/vulkan.hpp>
#include <iostream>
int main(){
    try{vurigami::query(VK_NULL_HANDLE,VK_NULL_HANDLE);}
    catch(const vurigami::Error& e){
        if(e.status==vurigami::Status::invalid_argument){std::cout<<"PASS installed consumer links and calls public API\n";return 0;}
    }
    return 1;
}
