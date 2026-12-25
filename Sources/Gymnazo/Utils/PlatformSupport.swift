/// Throws in the iOS Simulator, where MLX stops the process at its first operation.
func requireMLX() throws {
    #if targetEnvironment(simulator)
        throw GymnazoError.unsupportedPlatform(
            "MLX doesn't run in the iOS Simulator. Use a physical device, a Mac, or a typed "
                + "environment from Gymnazo.makeValue(_:).")
    #endif
}
