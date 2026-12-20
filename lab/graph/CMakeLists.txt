# lab/graph - what one decode pass of ~400 small kernels costs in launch overhead, and how to bring it near zero.
add_executable(lab_graph graph.cu)
target_link_libraries(lab_graph PRIVATE advapi32)
