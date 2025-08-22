# CMakeLists.txt
cmake_minimum_required(VERSION 3.12)
project(UnifiedMicroservice)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Enable all available SIMD instructions
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=native -O3 -ffast-math")
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -mfma")
        # Check for AVX512 support
        execute_process(COMMAND grep avx512 /proc/cpuinfo OUTPUT_VARIABLE AVX512_SUPPORT)
        if(AVX512_SUPPORT)
            set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx512f -mavx512cd")
        endif()
    endif()
endif()

# Find OpenMP
find_package(OpenMP REQUIRED)
if(OPENMP_FOUND)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
endif()

# Find dependencies
find_package(cpprestsdk REQUIRED)
find_package(OpenSSL REQUIRED)

# Add executable
add_executable(unified_microservice main.cpp)

# Link libraries
target_link_libraries(unified_microservice
    PRIVATE
    cpprestsdk::cpprest
    OpenSSL::SSL
    OpenSSL::Crypto
    ${OpenMP_CXX_FLAGS}
)

# Install target
install(TARGETS unified_microservice DESTINATION bin)