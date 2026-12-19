// Linear logical index for 64-lane groups tiled over a Vulkan XYZ grid.
// Callers keep their existing element-count bounds check before buffer access.
uint invocation64() {
    uint group=(gl_WorkGroupID.z*gl_NumWorkGroups.y+gl_WorkGroupID.y)*gl_NumWorkGroups.x+gl_WorkGroupID.x;
    return group*64u+gl_LocalInvocationID.x;
}
