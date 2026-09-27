cmake_minimum_required(VERSION 3.25)

project(crystals
    VERSION 0.1.0
    LANGUAGES CXX
)

add_executable(crystals
    src/main.cpp
    src/simulation.cpp
)

target_compile_features(crystals PRIVATE cxx_std_23)

find_package(Eigen3 REQUIRED)

target_link_libraries(crystals
    PRIVATE
        Eigen3::Eigen
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(crystals PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
elseif(MSVC)
    target_compile_options(crystals PRIVATE
        /W4
    )
endif()
