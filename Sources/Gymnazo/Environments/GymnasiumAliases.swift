/// A Gymnasium versioned id registered on top of a bundled Gymnazo environment.
///
/// Aliases reuse the base environment's entry point with Gymnasium's registered
/// keyword arguments, episode limit, and reward threshold, so code ported from
/// Python (`gym.make("CartPole-v1")`) behaves the same. Unversioned ids keep
/// Gymnazo's own defaults.
struct GymnasiumAlias: Sendable {
    let id: String
    let base: String
    let options: EnvOptions
    let maxEpisodeSteps: Int?
    let rewardThreshold: Double?

    /// Every versioned id registered by default, with Gymnasium's own spec values.
    static let all: [GymnasiumAlias] = [
        GymnasiumAlias(id: "CartPole-v0", base: "CartPole", maxEpisodeSteps: 200, rewardThreshold: 195),
        GymnasiumAlias(id: "CartPole-v1", base: "CartPole", maxEpisodeSteps: 500, rewardThreshold: 475),
        GymnasiumAlias(
            id: "MountainCar-v0", base: "MountainCar", maxEpisodeSteps: 200, rewardThreshold: -110),
        GymnasiumAlias(
            id: "MountainCarContinuous-v0",
            base: "MountainCarContinuous",
            maxEpisodeSteps: 999,
            rewardThreshold: 90
        ),
        GymnasiumAlias(id: "Pendulum-v1", base: "Pendulum", maxEpisodeSteps: 200, rewardThreshold: nil),
        GymnasiumAlias(id: "Acrobot-v1", base: "Acrobot", maxEpisodeSteps: 500, rewardThreshold: -100),
        GymnasiumAlias(
            id: "Blackjack-v1",
            base: "Blackjack",
            options: ["sab": true, "natural": false],
            maxEpisodeSteps: nil,
            rewardThreshold: nil
        ),
        GymnasiumAlias(
            id: "FrozenLake-v1",
            base: "FrozenLake",
            options: ["map_name": "4x4"],
            maxEpisodeSteps: 100,
            rewardThreshold: 0.70
        ),
        GymnasiumAlias(
            id: "FrozenLake8x8-v1",
            base: "FrozenLake8x8",
            options: ["map_name": "8x8"],
            maxEpisodeSteps: 200,
            rewardThreshold: 0.85
        ),
        GymnasiumAlias(
            id: "CliffWalking-v1", base: "CliffWalking", maxEpisodeSteps: nil, rewardThreshold: nil),
        GymnasiumAlias(
            id: "CliffWalkingSlippery-v1",
            base: "CliffWalking",
            options: ["is_slippery": true],
            maxEpisodeSteps: nil,
            rewardThreshold: nil
        ),
        GymnasiumAlias(id: "Taxi-v4", base: "Taxi", maxEpisodeSteps: 200, rewardThreshold: 8),
        GymnasiumAlias(
            id: "LunarLander-v3", base: "LunarLander", maxEpisodeSteps: 1000, rewardThreshold: 200),
        GymnasiumAlias(
            id: "LunarLanderContinuous-v3",
            base: "LunarLanderContinuous",
            maxEpisodeSteps: 1000,
            rewardThreshold: 200
        ),
        GymnasiumAlias(id: "CarRacing-v3", base: "CarRacing", maxEpisodeSteps: 1000, rewardThreshold: 900),
    ]

    init(
        id: String,
        base: String,
        options: EnvOptions = [:],
        maxEpisodeSteps: Int?,
        rewardThreshold: Double?
    ) {
        self.id = id
        self.base = base
        self.options = options
        self.maxEpisodeSteps = maxEpisodeSteps
        self.rewardThreshold = rewardThreshold
    }
}

extension EnvOptions {
    /// Returns these options with `overrides` taking precedence.
    func merging(_ overrides: EnvOptions) -> EnvOptions {
        var result = self
        result.storage.merge(overrides.storage) { _, new in new }
        return result
    }
}
