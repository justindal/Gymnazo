import Foundation

/// Throws in the iOS Simulator, where MLX stops the process at its first operation.
///
/// The README describes a changed copy of MLX that runs there. It needs `MLX_METAL_GPU_ARCH`, so
/// nothing is thrown when that variable is set.
func requireMLX() throws {
    #if targetEnvironment(simulator)
        guard ProcessInfo.processInfo.environment["MLX_METAL_GPU_ARCH"] == nil else { return }
        throw GymnazoError.unsupportedPlatform(
            "MLX doesn't run in the iOS Simulator. Use a physical device, a Mac, or a typed "
                + "environment from Gymnazo.makeValue(_:). The README has a workaround.")
    #endif
}
