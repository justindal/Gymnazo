import Foundation

/// Training subsets of the supplied Metro Run layouts.
public enum MetroRunnerCurriculum: String, Sendable, CaseIterable {
    case barriers, `static`, moving, full
}

/// Explicit offline unlocks for normal pickups; event and account-driven spawn sets remain excluded.
public struct MetroRunnerSpawnProfile: Sendable, Equatable {
    /// The pickup features treated as unlocked when spawning.
    public var unlockedFeatures: Set<String>
    /// Whether spawn rules that require loot box friendliness are allowed.
    public var lootBoxFriendly: Bool

    /// Creates a spawn profile.
    public init(unlockedFeatures: Set<String> = ["Magnet", "ScoreDoubler"], lootBoxFriendly: Bool = true) {
        self.unlockedFeatures = unlockedFeatures
        self.lootBoxFriendly = lootBoxFriendly
    }
}

/// Reward weights applied once per policy decision.
public struct MetroRunnerReward: Sendable, Equatable {
    /// Reward per unit of distance travelled.
    public var distanceScale: Double
    /// Reward per coin collected.
    public var coinWeight: Double
    /// Penalty for crashing.
    public var deathPenalty: Double

    /// Creates reward weights.
    public init(distanceScale: Double = 0.01, coinWeight: Double = 0.05, deathPenalty: Double = 5) {
        self.distanceScale = distanceScale
        self.coinWeight = coinWeight
        self.deathPenalty = deathPenalty
    }
}

/// Settings for the native Metro Run approximation.
public struct MetroRunnerConfig: Sendable, Equatable {
    /// Which layouts the route draws from.
    public var curriculum: MetroRunnerCurriculum
    /// Simulator frames per policy decision.
    public var frameSkip: Int
    /// Simulated seconds before the episode is truncated.
    public var maxEpisodeSeconds: Double
    /// Reward weights.
    public var reward: MetroRunnerReward
    /// A catalog section the route is limited to, or `nil` for all.
    public var section: String?
    /// The power-up upgrade level, from 0 to 6.
    public var powerLevel: Int
    /// Which pickups may spawn.
    public var spawnProfile: MetroRunnerSpawnProfile

    /// Creates a configuration. Each parameter sets the property of the same name.
    public init(
        curriculum: MetroRunnerCurriculum = .full,
        frameSkip: Int = 4,
        maxEpisodeSeconds: Double = 300,
        reward: MetroRunnerReward = MetroRunnerReward(),
        section: String? = nil,
        powerLevel: Int = 0,
        spawnProfile: MetroRunnerSpawnProfile = MetroRunnerSpawnProfile()
    ) {
        self.curriculum = curriculum
        self.frameSkip = frameSkip
        self.maxEpisodeSeconds = maxEpisodeSeconds
        self.reward = reward
        self.section = section
        self.powerLevel = powerLevel
        self.spawnProfile = spawnProfile
    }

    func validate() throws {
        guard (0...6).contains(powerLevel), frameSkip > 0, maxEpisodeSeconds.isFinite, maxEpisodeSeconds > 0,
            (maxEpisodeSeconds * 60).rounded(.up) < Double(Int.max),
            reward.distanceScale.isFinite, reward.coinWeight.isFinite,
            reward.deathPenalty.isFinite
        else {
            throw GymnazoError.invalidConfiguration("MetroRunner requires powerLevel 0...6, positive frameSkip, finite positive duration and finite reward weights.")
        }
    }

    static func from(options: EnvOptions) throws -> Self {
        let supported: Set<String> = ["config", "render_mode"]
        guard Set(options.storage.keys).isSubset(of: supported) else {
            throw GymnazoError.invalidConfiguration("MetroRunner accepts config and render_mode creation options.")
        }
        if let value = options["config"] {
            guard let config = value as? Self else {
                throw GymnazoError.invalidConfiguration("MetroRunner config must be MetroRunnerConfig.")
            }
            return config
        }
        return Self()
    }
}

/// Discrete swipe-style commands. A command is applied only on the first physics tick.
public enum MetroRunnerAction: Int, Sendable, CaseIterable {
    case none, left, right, jump, down
}
