#include <origami/webgpu.hpp>
#include <iostream>
int main(){try{origami::webgpu::query(nullptr);}catch(const origami::webgpu::Error& e){if(e.status==origami::webgpu::Status::invalid_argument){std::cout<<"PASS installed C++ WebGPU consumer\n";return 0;}}return 1;}
