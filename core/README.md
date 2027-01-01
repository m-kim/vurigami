# Vurigami core

`Vurigami::Core` contains the C++17 kernel catalogue, ranking profiles and Stream-K
partition/workspace calculations shared by GPU backends. It has no GPU SDK or
runtime dependency. Public matrix axes retain the column-major TN/NT convention.
This extraction preserves the existing catalogue, scores and scheduling behavior.

Build and test without a GPU SDK from the repository root:

```sh
cmake -S . -B build/core -DVURIGAMI_BUILD_VULKAN=OFF
cmake --build build/core
ctest --test-dir build/core --output-on-failure
```

Installed consumers use `find_package(Vurigami 0.1 CONFIG REQUIRED COMPONENTS Core)` and link
`Vurigami::Core`. Include `<vurigami/core/layouts.hpp>` for the orientation-aware
catalogue, enumeration and scoring interfaces. These interfaces expose the
prototype's existing model structures; profiles remain specific to the currently
supported device family and have not been retuned during extraction.
