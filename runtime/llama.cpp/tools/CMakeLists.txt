# dependencies

find_package(Threads REQUIRED)

# flags

llama_add_compile_flags()

# tools

add_subdirectory(completion)
