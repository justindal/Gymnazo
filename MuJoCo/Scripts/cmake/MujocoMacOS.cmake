# Replaces MuJoCo's own cmake/MujocoMacOS.cmake, which passes -mmacosx-version-min and so
# cannot build for iOS. The deployment target comes from CMAKE_OSX_DEPLOYMENT_TARGET instead.
set(MUJOCO_MACOS_COMPILE_OPTIONS "")
set(MUJOCO_MACOS_LINK_OPTIONS "")

function(enforce_mujoco_macosx_min_version)
endfunction()
