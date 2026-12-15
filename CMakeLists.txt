cmake_minimum_required(VERSION 3.16)
project(xaiurag VERSION 0.8.23 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(XAIURAG_BUILD_TESTS "Build C++ tests" ON)
option(XAIURAG_BUILD_EXAMPLES "Build C++ examples" ON)
option(XAIURAG_BUILD_PYTHON "Build the Python extension module" OFF)

# --- libcurl (for network-backed providers) -------------------------------
find_package(CURL REQUIRED)

# --- xaiurag core library -------------------------------------------------
# Persistence is xaiurag's own append-only binary store (src/binary_store.cpp).
# There is no SQL and no database dependency.
add_library(xaiurag STATIC
  src/xaiurag.cpp
  src/binary_store.cpp
  src/vector_index.cpp
  src/providers.cpp
  src/config.cpp)
target_include_directories(xaiurag PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(xaiurag PUBLIC CURL::libcurl)
set_target_properties(xaiurag PROPERTIES POSITION_INDEPENDENT_CODE ON)

# --- Tests ----------------------------------------------------------------
if(XAIURAG_BUILD_TESTS)
  enable_testing()
  add_executable(xaiurag_tests src/tests/test_xaiurag.cpp)
  target_link_libraries(xaiurag_tests PRIVATE xaiurag)
  add_test(NAME xaiurag_tests COMMAND xaiurag_tests)
endif()

# --- Examples -------------------------------------------------------------
if(XAIURAG_BUILD_EXAMPLES)
  add_executable(demo examples/demo.cpp)
  target_link_libraries(demo PRIVATE xaiurag)

  add_executable(demochat examples/demochat.cpp)
  target_link_libraries(demochat PRIVATE xaiurag)

  add_executable(benchmark examples/benchmark.cpp)
  target_link_libraries(benchmark PRIVATE xaiurag)
endif()

# --- Python module (optional) ---------------------------------------------
if(XAIURAG_BUILD_PYTHON)
  add_subdirectory(python)
endif()

# --- Install --------------------------------------------------------------
# For plain C++ consumers (make install). When scikit-build-core drives the
# build to produce the Python wheel, SKBUILD is set and we skip these so the
# wheel contains only the Python package (module + __init__ + ini), not the
# static lib, headers, or ini copy under bin/.
if(NOT SKBUILD)
  install(TARGETS xaiurag
          ARCHIVE DESTINATION lib)
  install(DIRECTORY include/ DESTINATION include)
  install(FILES src/xaiurag.ini DESTINATION bin OPTIONAL)
endif()
