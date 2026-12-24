import Gymnazo

/// MuJoCo environments for Gymnazo.
public enum GymnazoMuJoCo {
    /// Adds the MuJoCo environments to Gymnazo's registries.
    ///
    /// Call it once, before making one of them:
    ///
    /// ```swift
    /// await GymnazoMuJoCo.register()
    /// var env = try await Gymnazo.make("InvertedPendulum-v5")
    /// ```
    public static func register() async {
        for id in ["InvertedPendulum", "InvertedPendulum-v5"] {
            await registerInvertedPendulum(id: id)
        }
    }

    private static func registerInvertedPendulum(id: String) async {
        let displayName = "Inverted Pendulum"
        let description = "Push a cart along a rail to keep its pole upright."
        let metadata = EnvMetadata(renderModes: [.human, .rgbArray], renderFPS: 25)

        await Gymnazo.register(
            id: id,
            displayName: displayName,
            description: description,
            category: .other,
            metadata: metadata,
            entryPoint: { options in
                try validate(options, supported: ["render_mode", "frame_skip", "reset_noise_scale"])
                return try InvertedPendulum(
                    renderMode: renderMode(options),
                    frameSkip: integer(options, "frame_skip", default: 2),
                    resetNoiseScale: number(options, "reset_noise_scale", default: 0.01)
                )
            },
            maxEpisodeSteps: 1_000,
            rewardThreshold: 950
        )
        await Gymnazo.registerValue(
            ValueEnvSpec(
                id: id,
                entryPoint: { options in
                    try validate(options, supported: ["frame_skip", "reset_noise_scale"])
                    return AnyValueEnvironment(
                        id: id,
                        try InvertedPendulumValueEnvironment(
                            frameSkip: integer(options, "frame_skip", default: 2),
                            resetNoiseScale: number(options, "reset_noise_scale", default: 0.01)
                        )
                    )
                },
                displayName: displayName,
                description: description,
                category: .other,
                metadata: metadata,
                maxEpisodeSteps: 1_000,
                rewardThreshold: 950
            )
        )
    }
}

private func validate(_ options: EnvOptions, supported: Set<String>) throws {
    if let unknown = options.storage.keys.sorted().first(where: { !supported.contains($0) }) {
        throw GymnazoError.invalidConfiguration("InvertedPendulum has no option \(unknown).")
    }
}

private func renderMode(_ options: EnvOptions) throws -> RenderMode? {
    switch options["render_mode"] {
    case nil:
        return nil
    case let mode as RenderMode:
        return mode
    case let name as String:
        if let mode = RenderMode(rawValue: name) { return mode }
        fallthrough
    default:
        throw GymnazoError.invalidConfiguration("render_mode must be a render mode or its name.")
    }
}

private func integer(_ options: EnvOptions, _ key: String, default value: Int) throws -> Int {
    guard let option = options[key] else { return value }
    guard let integer = option as? Int else {
        throw GymnazoError.invalidConfiguration("\(key) must be an integer.")
    }
    return integer
}

private func number(_ options: EnvOptions, _ key: String, default value: Double) throws -> Double {
    switch options[key] {
    case nil: return value
    case let number as Double: return number
    case let number as Float: return Double(number)
    case let number as Int: return Double(number)
    default: throw GymnazoError.invalidConfiguration("\(key) must be a number.")
    }
}
