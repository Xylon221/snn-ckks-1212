cmake_minimum_required(VERSION 3.20)
project(snn_ckks LANGUAGES CXX)

find_package(OpenFHE CONFIG REQUIRED)
find_package(OpenMP REQUIRED)

add_executable(snn_ckks main.cpp)
target_compile_features(snn_ckks PRIVATE cxx_std_17)
target_include_directories(snn_ckks SYSTEM PRIVATE
    "${OpenFHE_INCLUDE}"
    "${OpenFHE_INCLUDE}/core"
    "${OpenFHE_INCLUDE}/pke"
    "${OpenFHE_INCLUDE}/binfhe"
    "${OpenFHE_INCLUDE}/third-party/include"
)
target_link_directories(snn_ckks PRIVATE "${OpenFHE_LIBDIR}")
target_link_libraries(snn_ckks PRIVATE ${OpenFHE_SHARED_LIBRARIES} OpenMP::OpenMP_CXX)
