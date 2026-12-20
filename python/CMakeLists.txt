# Builds the _xaiurag Python extension module via pybind11.
# Invoked from the top-level CMakeLists when -DXAIURAG_BUILD_PYTHON=ON.

# Ask only for Development.Module (ABI/headers to build a loadable module), NOT
# the full Development component — the latter also hunts for libpython to link
# against, which is absent in the manylinux wheel-build containers and makes the
# configure step fail. scikit-build-core / pybind11 provide what's needed.
find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)

# Locate pybind11 either as an installed CMake package or via `python -m pybind11`.
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
  execute_process(
    COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
  find_package(pybind11 CONFIG REQUIRED)
endif()

pybind11_add_module(_xaiurag bindings.cpp)
target_link_libraries(_xaiurag PRIVATE xaiurag)

# Drop the compiled module next to the Python package so it's importable for
# in-tree runs (ctest, local `python3 tests/...`).
set_target_properties(_xaiurag PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/xaiurag)

# When building the wheel (scikit-build-core), install the module into the
# package so it is actually packaged. Harmless for plain core builds.
install(TARGETS _xaiurag LIBRARY DESTINATION xaiurag)
