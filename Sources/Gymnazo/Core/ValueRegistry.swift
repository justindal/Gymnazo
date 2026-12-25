/// Registration metadata and construction closure for a typed environment.
public struct ValueEnvSpec: Sendable {
    /// Creates the type-erased environment from creation options.
    public typealias EntryPoint = @Sendable (EnvOptions) throws -> AnyValueEnvironment

    /// The environment identifier.
    public let id: String
    /// Creates the environment.
    public let entryPoint: EntryPoint
    /// A human-readable name.
    public let displayName: String?
    /// A description of the environment.
    public let description: String?
    /// The group the environment is listed under.
    public let category: EnvCategory?
    /// Rendering capabilities and timing.
    public let metadata: EnvMetadata
    /// The step limit ``TimeLimit`` enforces, or `nil` for none.
    public let maxEpisodeSteps: Int?
    /// The episode return at which the environment counts as solved.
    public let rewardThreshold: Double?
    /// Whether the environment is nondeterministic even with a fixed seed.
    public let nondeterministic: Bool

    /// Creates a typed environment specification.
    ///
    /// - Parameters:
    ///   - id: Stable environment identifier.
    ///   - entryPoint: Closure that constructs the actor-owned environment.
    ///   - displayName: Optional human-readable name.
    ///   - description: Optional environment description.
    ///   - category: Optional environment category.
    ///   - metadata: Optional rendering metadata.
    ///   - maxEpisodeSteps: Optional default episode limit.
    ///   - rewardThreshold: Optional reward threshold.
    ///   - nondeterministic: Whether seeded execution may still vary.
    public init(
        id: String,
        entryPoint: @escaping EntryPoint,
        displayName: String? = nil,
        description: String? = nil,
        category: EnvCategory? = nil,
        metadata: EnvMetadata? = nil,
        maxEpisodeSteps: Int? = nil,
        rewardThreshold: Double? = nil,
        nondeterministic: Bool = false
    ) {
        self.id = id
        self.entryPoint = entryPoint
        self.displayName = displayName
        self.description = description
        self.category = category
        self.metadata = metadata ?? EnvMetadata.bundled(id: id)
        self.maxEpisodeSteps = maxEpisodeSteps
        self.rewardThreshold = rewardThreshold
        self.nondeterministic = nondeterministic
    }
}

/// Actor-isolated registry for typed value environments.
public actor ValueGymnazoRegistry {
    /// The shared registry.
    public static let shared = ValueGymnazoRegistry()

    private var specs: [String: ValueEnvSpec] = [:]
    private var initialized = false

    /// Creates an empty registry that installs bundled environments lazily.
    public init() {}

    /// Registers or replaces a typed environment specification.
    ///
    /// - Parameter spec: The specification to register.
    public func register(_ spec: ValueEnvSpec) {
        specs[spec.id] = spec
    }

    /// Returns registered ids in stable sorted order.
    public func ids() -> [String] {
        initializeIfNeeded()
        return specs.keys.sorted()
    }

    /// Returns all registered typed environment specifications.
    public func environmentSpecs() -> [String: ValueEnvSpec] {
        initializeIfNeeded()
        return specs
    }

    /// Returns whether an id is registered.
    ///
    /// - Parameter id: The environment identifier to check.
    /// - Returns: `true` when the registry contains the identifier.
    public func isRegistered(_ id: String) -> Bool {
        initializeIfNeeded()
        return specs[id] != nil
    }

    /// Constructs an actor-owned typed environment by id.
    ///
    /// - Parameters:
    ///   - id: Registered environment identifier.
    ///   - maxEpisodeSteps: Optional override for the episode limit.
    ///   - options: Constructor options passed to the entry point.
    /// - Returns: An actor-owned typed environment.
    /// - Throws: If the id is unregistered or construction fails.
    public func make(
        _ id: String,
        maxEpisodeSteps: Int? = nil,
        options: EnvOptions = [:]
    ) async throws -> AnyValueEnvironment {
        initializeIfNeeded()
        guard let spec = specs[id] else {
            throw GymnazoError.unregisteredEnvironment(id: id)
        }
        let environment = try spec.entryPoint(options)
        try await environment.applyTimeLimit(maxEpisodeSteps ?? spec.maxEpisodeSteps)
        return environment
    }

    private func initializeIfNeeded() {
        guard !initialized else { return }
        initialized = true

        let cartPole = ValueEnvSpec(
            id: "CartPole",
            entryPoint: Self.cartPoleEntryPoint(id: "CartPole"),
            displayName: "Cart Pole",
            description: "Balance a pole on a moving cart by applying left or right forces.",
            category: .classicControl,
            maxEpisodeSteps: 500,
            rewardThreshold: 475
        )
        let mountainCar = ValueEnvSpec(
            id: "MountainCar",
            entryPoint: Self.mountainCarEntryPoint(id: "MountainCar"),
            displayName: "Mountain Car",
            description: "Drive a car up a steep hill using momentum.",
            category: .classicControl,
            maxEpisodeSteps: 200,
            rewardThreshold: -110
        )
        let pendulum = ValueEnvSpec(
            id: "Pendulum",
            entryPoint: Self.pendulumEntryPoint(id: "Pendulum"),
            displayName: "Pendulum",
            description: "Swing an underactuated pendulum upright with continuous torque.",
            category: .classicControl,
            maxEpisodeSteps: 200
        )
        let acrobot = ValueEnvSpec(
            id: "Acrobot",
            entryPoint: Self.acrobotEntryPoint(id: "Acrobot"),
            displayName: "Acrobot",
            description: "Swing a two-link underactuated system above a target height.",
            category: .classicControl,
            maxEpisodeSteps: 500,
            rewardThreshold: -100
        )
        let mountainCarContinuous = ValueEnvSpec(
            id: "MountainCarContinuous",
            entryPoint: Self.mountainCarContinuousEntryPoint(
                id: "MountainCarContinuous"
            ),
            displayName: "Mountain Car Continuous",
            description: "Drive a car up a steep hill using continuous force.",
            category: .classicControl,
            maxEpisodeSteps: 999,
            rewardThreshold: 90
        )

        specs[cartPole.id] = cartPole
        specs[mountainCar.id] = mountainCar
        specs[pendulum.id] = pendulum
        specs[acrobot.id] = acrobot
        specs[mountainCarContinuous.id] = mountainCarContinuous
        installBundledEnvironmentSpecs()
        installGymnasiumAliases()
    }

    /// Registers Gymnasium's versioned ids with Gymnasium's options, limits and thresholds.
    private func installGymnasiumAliases() {
        for alias in GymnasiumAlias.all {
            guard specs[alias.id] == nil, let base = specs[alias.base] else { continue }
            let baseEntryPoint = base.entryPoint
            let aliasOptions = alias.options
            install(
                ValueEnvSpec(
                    id: alias.id,
                    entryPoint: { options in try baseEntryPoint(aliasOptions.merging(options)) },
                    displayName: base.displayName,
                    description: base.description,
                    category: base.category,
                    metadata: base.metadata,
                    maxEpisodeSteps: alias.maxEpisodeSteps,
                    rewardThreshold: alias.rewardThreshold,
                    nondeterministic: base.nondeterministic
                )
            )
        }
    }

    private func installBundledEnvironmentSpecs() {
        install(
            ValueEnvSpec(
                id: "Drone",
                entryPoint: Self.droneEntryPoint(id: "Drone"),
                displayName: "Drone",
                description: "Fly a drone with two rotors to a target and hold it there.",
                category: .classicControl,
                maxEpisodeSteps: 250
            )
        )
        install(
            ValueEnvSpec(
                id: "MetroRunner-v0",
                entryPoint: { options in
                    AnyValueEnvironment(id: "MetroRunner-v0", try MetroRunnerValueEnvironment(
                        config: MetroRunnerConfig.from(options: options)))
                },
                displayName: "Metro Run",
                description: "Dodge trains and barriers in a three-lane runner approximation.",
                category: .arcade
            )
        )
        install(
            ValueEnvSpec(
                id: "FrozenLake",
                entryPoint: Self.frozenLakeEntryPoint(id: "FrozenLake"),
                displayName: "Frozen Lake",
                description: "Navigate a frozen lake without falling into holes.",
                category: .toyText,
                maxEpisodeSteps: 100,
                rewardThreshold: 0.70
            )
        )
        install(
            ValueEnvSpec(
                id: "FrozenLake8x8",
                entryPoint: Self.frozenLakeEntryPoint(
                    id: "FrozenLake8x8",
                    defaultMap: "8x8"
                ),
                displayName: "Frozen Lake 8x8",
                description: "Navigate a larger frozen lake without falling into holes.",
                category: .toyText,
                maxEpisodeSteps: 200,
                rewardThreshold: 0.85
            )
        )
        install(
            ValueEnvSpec(
                id: "Blackjack",
                entryPoint: Self.blackjackEntryPoint(id: "Blackjack"),
                displayName: "Blackjack",
                description: "Learn when to hit or stand against a dealer.",
                category: .toyText
            )
        )
        install(
            ValueEnvSpec(
                id: "Taxi",
                entryPoint: Self.taxiEntryPoint(id: "Taxi"),
                displayName: "Taxi",
                description: "Pick up and deliver passengers in a grid world.",
                category: .toyText,
                maxEpisodeSteps: 200,
                rewardThreshold: 8
            )
        )
        install(
            ValueEnvSpec(
                id: "CliffWalking",
                entryPoint: Self.cliffWalkingEntryPoint(id: "CliffWalking"),
                displayName: "Cliff Walking",
                description: "Reach the goal while avoiding the cliff.",
                category: .toyText,
                maxEpisodeSteps: 200
            )
        )
        install(
            ValueEnvSpec(
                id: "KeyDoor",
                entryPoint: Self.keyDoorEntryPoint(id: "KeyDoor"),
                displayName: "Key and Door",
                description: "Fetch the key to unlock the door, then reach the goal.",
                category: .toyText,
                maxEpisodeSteps: 200
            )
        )
        install(
            ValueEnvSpec(
                id: "FlappyBird",
                entryPoint: Self.flappyBirdEntryPoint(id: "FlappyBird"),
                displayName: "Flappy Bird",
                description: "Fly through moving pipe gaps by choosing when to flap.",
                category: .arcade,
                maxEpisodeSteps: 10_000
            )
        )
        install(
            ValueEnvSpec(
                id: "Snake",
                entryPoint: Self.snakeEntryPoint(id: "Snake"),
                displayName: "Snake",
                description: "Grow a snake by collecting food without hitting walls or its body.",
                category: .arcade,
                maxEpisodeSteps: 1_000
            )
        )
        install(
            ValueEnvSpec(
                id: "Minesweeper",
                entryPoint: Self.minesweeperEntryPoint(id: "Minesweeper"),
                displayName: "Minesweeper",
                description: "Open every safe cell of a board without opening a mine.",
                category: .arcade,
                maxEpisodeSteps: 1_000
            )
        )
        install(
            ValueEnvSpec(
                id: "BrickBreaker",
                entryPoint: Self.brickBreakerEntryPoint(id: "BrickBreaker"),
                displayName: "Brick Breaker",
                description: "Bounce a ball off the paddle to clear a wall of bricks.",
                category: .arcade,
                maxEpisodeSteps: 2_000
            )
        )
        install(
            ValueEnvSpec(
                id: "2048",
                entryPoint: Self.twentyFortyEightEntryPoint(id: "2048"),
                displayName: "2048",
                description: "Combine matching tiles to reach the highest possible value.",
                category: .arcade,
                maxEpisodeSteps: 10_000
            )
        )
        install(
            ValueEnvSpec(
                id: "FallingBlocks",
                entryPoint: Self.fallingBlocksEntryPoint(id: "FallingBlocks"),
                displayName: "Falling Blocks",
                description: "Place falling pieces so that they fill and clear whole lines.",
                category: .arcade,
                maxEpisodeSteps: 1_000
            )
        )
        install(
            ValueEnvSpec(
                id: "LunarLander",
                entryPoint: Self.lunarLanderEntryPoint(
                    id: "LunarLander",
                    continuous: false
                ),
                displayName: "Lunar Lander",
                description: "Land a rocket using discrete thruster controls.",
                category: .box2D,
                maxEpisodeSteps: 1000,
                rewardThreshold: 200
            )
        )
        install(
            ValueEnvSpec(
                id: "LunarLanderContinuous",
                entryPoint: Self.lunarLanderEntryPoint(
                    id: "LunarLanderContinuous",
                    continuous: true
                ),
                displayName: "Lunar Lander Continuous",
                description: "Land a rocket using continuous thruster controls.",
                category: .box2D,
                maxEpisodeSteps: 1000,
                rewardThreshold: 200
            )
        )
        install(
            ValueEnvSpec(
                id: "CarRacing",
                entryPoint: Self.carRacingEntryPoint(
                    id: "CarRacing",
                    continuous: true
                ),
                displayName: "Car Racing",
                description: "Race around a generated track with continuous controls.",
                category: .box2D,
                maxEpisodeSteps: 1000,
                rewardThreshold: 900
            )
        )
        install(
            ValueEnvSpec(
                id: "CarRacingDiscrete",
                entryPoint: Self.carRacingEntryPoint(
                    id: "CarRacingDiscrete",
                    continuous: false
                ),
                displayName: "Car Racing Discrete",
                description: "Race around a generated track with discrete controls.",
                category: .box2D,
                maxEpisodeSteps: 1000,
                rewardThreshold: 900
            )
        )
    }

    private func install(_ spec: ValueEnvSpec) {
        specs[spec.id] = spec
    }

    private static func cartPoleEntryPoint(id: String) -> ValueEnvSpec.EntryPoint {
        { options in
            try EnvOptionParser.validate(options, supported: ["sutton_barto_reward"], environment: "CartPole")
            return AnyValueEnvironment(
                id: id,
                try CartPoleValueEnvironment(
                    suttonBartoReward: try EnvOptionParser.bool(
                        options, "sutton_barto_reward", default: false)
                )
            )
        }
    }

    private static func brickBreakerEntryPoint(id: String) -> ValueEnvSpec.EntryPoint {
        { options in
            try EnvOptionParser.validate(options, supported: [], environment: "BrickBreaker")
            return AnyValueEnvironment(id: id, try BrickBreakerValueEnvironment())
        }
    }

    private static func flappyBirdEntryPoint(id: String) -> ValueEnvSpec.EntryPoint {
        { options in
            try EnvOptionParser.validate(options, supported: [], environment: "FlappyBird")
            return AnyValueEnvironment(id: id, try FlappyBirdValueEnvironment())
        }
    }

    private static func snakeEntryPoint(id: String) -> ValueEnvSpec.EntryPoint {
        { options in
            try EnvOptionParser.validate(options, supported: [], environment: "Snake")
            return AnyValueEnvironment(id: id, try SnakeValueEnvironment())
        }
    }

    private static func minesweeperEntryPoint(id: String) -> ValueEnvSpec.EntryPoint {
        { options in
            try EnvOptionParser.validate(
                options, supported: ["width", "height", "mines"], environment: "Minesweeper")
            return AnyValueEnvironment(
                id: id,
                try MinesweeperValueEnvironment(
                    width: try EnvOptionParser.int(options, "width", default: 5),
                    height: try EnvOptionParser.int(options, "height", default: 5),
                    mines: try EnvOptionParser.int(options, "mines", default: 3)
                )
            )
        }
    }

    private static func twentyFortyEightEntryPoint(id: String) -> ValueEnvSpec.EntryPoint {
        { options in
            try EnvOptionParser.validate(options, supported: [], environment: "2048")
            return AnyValueEnvironment(id: id, try TwentyFortyEightValueEnvironment())
        }
    }

    private static func fallingBlocksEntryPoint(id: String) -> ValueEnvSpec.EntryPoint {
        { options in
            try EnvOptionParser.validate(
                options, supported: ["width", "height", "observes_board"],
                environment: "FallingBlocks")
            return AnyValueEnvironment(
                id: id,
                try FallingBlocksValueEnvironment(
                    width: try EnvOptionParser.int(options, "width", default: 6),
                    height: try EnvOptionParser.int(options, "height", default: 12),
                    observesBoard: try EnvOptionParser.bool(
                        options, "observes_board", default: false)
                )
            )
        }
    }

    private static func mountainCarEntryPoint(id: String) -> ValueEnvSpec.EntryPoint {
        { options in
            try EnvOptionParser.validate(options, supported: ["goal_velocity"], environment: "MountainCar")
            return AnyValueEnvironment(
                id: id,
                try MountainCarValueEnvironment(
                    goalVelocity: try EnvOptionParser.float(options, "goal_velocity", default: 0)
                )
            )
        }
    }

    private static func pendulumEntryPoint(id: String) -> ValueEnvSpec.EntryPoint {
        { options in
            try EnvOptionParser.validate(options, supported: ["g"], environment: "Pendulum")
            return AnyValueEnvironment(
                id: id,
                try PendulumValueEnvironment(g: try EnvOptionParser.float(options, "g", default: 10))
            )
        }
    }

    private static func droneEntryPoint(id: String) -> ValueEnvSpec.EntryPoint {
        { options in
            try EnvOptionParser.validate(
                options,
                supported: ["enable_wind", "wind_power", "moving_target"],
                environment: "Drone"
            )
            return AnyValueEnvironment(
                id: id,
                try DroneValueEnvironment(
                    enableWind: try EnvOptionParser.bool(options, "enable_wind", default: false),
                    windPower: try EnvOptionParser.double(options, "wind_power", default: 1),
                    movingTarget: try EnvOptionParser.bool(options, "moving_target", default: false)
                )
            )
        }
    }

    private static func acrobotEntryPoint(id: String) -> ValueEnvSpec.EntryPoint {
        { options in
            try EnvOptionParser.validate(
                options, supported: ["torque_noise_max", "book_or_nips"], environment: "Acrobot")
            let mode = try EnvOptionParser.string(options, "book_or_nips", default: "book")
            guard mode == "book" || mode == "nips" else {
                throw GymnazoError.invalidConfiguration("book_or_nips must be book or nips.")
            }
            return AnyValueEnvironment(
                id: id,
                try AcrobotValueEnvironment(
                    torqueNoiseMax: try EnvOptionParser.float(options, "torque_noise_max", default: 0),
                    useNipsDynamics: mode == "nips"
                )
            )
        }
    }

    private static func mountainCarContinuousEntryPoint(
        id: String
    ) -> ValueEnvSpec.EntryPoint {
        { options in
            try EnvOptionParser.validate(
                options, supported: ["goal_velocity"], environment: "MountainCarContinuous")
            return AnyValueEnvironment(
                id: id,
                try MountainCarContinuousValueEnvironment(
                    goalVelocity: try EnvOptionParser.float(options, "goal_velocity", default: 0)
                )
            )
        }
    }

    private static func frozenLakeEntryPoint(
        id: String,
        defaultMap: String = "4x4"
    ) -> ValueEnvSpec.EntryPoint {
        { options in
            try EnvOptionParser.validate(
                options,
                supported: ["desc", "map_name", "is_slippery", "success_rate", "reward_schedule"],
                environment: id
            )
            return AnyValueEnvironment(
                id: id,
                try FrozenLakeValueEnvironment(
                    desc: try EnvOptionParser.stringArray(options, "desc"),
                    mapName: try EnvOptionParser.string(options, "map_name", default: defaultMap),
                    isSlippery: try EnvOptionParser.bool(options, "is_slippery", default: true),
                    successRate: Float(
                        try EnvOptionParser.probability(options, "success_rate", default: 1.0 / 3.0)),
                    rewardSchedule: try EnvOptionParser.rewardSchedule(options)
                )
            )
        }
    }

    private static func blackjackEntryPoint(id: String) -> ValueEnvSpec.EntryPoint {
        { options in
            try EnvOptionParser.validate(options, supported: ["natural", "sab"], environment: "Blackjack")
            return AnyValueEnvironment(
                id: id,
                try BlackjackValueEnvironment(
                    natural: try EnvOptionParser.bool(options, "natural", default: false),
                    sab: try EnvOptionParser.bool(options, "sab", default: false)
                )
            )
        }
    }

    private static func taxiEntryPoint(id: String) -> ValueEnvSpec.EntryPoint {
        { options in
            try EnvOptionParser.validate(
                options,
                supported: ["is_rainy", "fickle_passenger", "rainy_probability", "fickle_probability"],
                environment: "Taxi"
            )
            return AnyValueEnvironment(
                id: id,
                try TaxiValueEnvironment(
                    isRainy: try EnvOptionParser.bool(options, "is_rainy", default: false),
                    ficklePassenger: try EnvOptionParser.bool(options, "fickle_passenger", default: false),
                    rainyProbability: try EnvOptionParser.probability(
                        options, "rainy_probability", default: 0.8),
                    fickleProbability: try EnvOptionParser.probability(
                        options, "fickle_probability", default: 0.3)
                )
            )
        }
    }

    private static func cliffWalkingEntryPoint(id: String) -> ValueEnvSpec.EntryPoint {
        { options in
            try EnvOptionParser.validate(options, supported: ["is_slippery"], environment: "CliffWalking")
            return AnyValueEnvironment(
                id: id,
                try CliffWalkingValueEnvironment(
                    isSlippery: try EnvOptionParser.bool(options, "is_slippery", default: false)
                )
            )
        }
    }

    private static func keyDoorEntryPoint(id: String) -> ValueEnvSpec.EntryPoint {
        { options in
            try EnvOptionParser.validate(
                options, supported: ["size", "key_reward"], environment: "KeyDoor")
            return AnyValueEnvironment(
                id: id,
                try KeyDoorValueEnvironment(
                    size: try EnvOptionParser.int(options, "size", default: 8),
                    keyReward: try EnvOptionParser.double(options, "key_reward", default: 0)
                )
            )
        }
    }

    /// Gymnasium's `continuous` option selects the discrete or continuous lander.
    private static func lunarLanderEntryPoint(
        id: String,
        continuous continuousDefault: Bool
    ) -> ValueEnvSpec.EntryPoint {
        { options in
            try EnvOptionParser.validate(
                options,
                supported: ["continuous", "gravity", "enable_wind", "wind_power", "turbulence_power"],
                environment: id
            )
            let gravity = try EnvOptionParser.float(options, "gravity", default: -10)
            let enableWind = try EnvOptionParser.bool(options, "enable_wind", default: false)
            let windPower = try EnvOptionParser.float(options, "wind_power", default: 15)
            let turbulencePower = try EnvOptionParser.float(options, "turbulence_power", default: 1.5)
            if try EnvOptionParser.bool(options, "continuous", default: continuousDefault) {
                let base = try LunarLanderContinuous(
                    gravity: gravity,
                    enableWind: enableWind,
                    windPower: windPower,
                    turbulencePower: turbulencePower
                )
                let storage = LunarLanderContinuousValueStorage(base)
                return AnyValueEnvironment(
                    id: id,
                    storage: storage,
                    observationSpace: AnyValueSpace(try lunarLanderObservationSpace()),
                    actionSpace: AnyValueSpace(
                        try BoxValueSpace(
                            low: try TensorValue([-1, -1], shape: [2]),
                            high: try TensorValue([1, 1], shape: [2])
                        )
                    )
                )
            }
            let base = try LunarLander(
                gravity: gravity,
                enableWind: enableWind,
                windPower: windPower,
                turbulencePower: turbulencePower
            )
            let storage = LunarLanderValueStorage(base)
            return AnyValueEnvironment(
                id: id,
                storage: storage,
                observationSpace: AnyValueSpace(try lunarLanderObservationSpace()),
                actionSpace: AnyValueSpace(try DiscreteValueSpace(n: 4))
            )
        }
    }

    /// Gymnasium's `continuous: false` selects the five-action car.
    private static func carRacingEntryPoint(
        id: String,
        continuous continuousDefault: Bool
    ) -> ValueEnvSpec.EntryPoint {
        { options in
            try EnvOptionParser.validate(
                options,
                supported: ["continuous", "lap_complete_percent", "domain_randomize"],
                environment: id
            )
            let lapComplete = Float(
                try EnvOptionParser.probability(options, "lap_complete_percent", default: 0.95))
            let randomize = try EnvOptionParser.bool(options, "domain_randomize", default: false)
            if try EnvOptionParser.bool(options, "continuous", default: continuousDefault) {
                let base = CarRacing(
                    lapCompletePercent: lapComplete,
                    domainRandomize: randomize
                )
                let storage = CarRacingValueStorage(base)
                return AnyValueEnvironment(
                    id: id,
                    storage: storage,
                    observationSpace: AnyValueSpace(
                        try BoxValueSpace(low: 0, high: 255, shape: [96, 96, 3])
                    ),
                    actionSpace: AnyValueSpace(
                        try BoxValueSpace(
                            low: try TensorValue([-1, 0, 0], shape: [3]),
                            high: try TensorValue([1, 1, 1], shape: [3])
                        )
                    )
                )
            }
            let base = CarRacingDiscrete(
                lapCompletePercent: lapComplete,
                domainRandomize: randomize
            )
            let storage = CarRacingDiscreteValueStorage(base)
            return AnyValueEnvironment(
                id: id,
                storage: storage,
                observationSpace: AnyValueSpace(
                    try BoxValueSpace(low: 0, high: 255, shape: [96, 96, 3])
                ),
                actionSpace: AnyValueSpace(try DiscreteValueSpace(n: 5))
            )
        }
    }

    private static func lunarLanderObservationSpace() throws -> BoxValueSpace {
        try BoxValueSpace(
            low: try TensorValue(
                [-2.5, -2.5, -10, -10, -2 * .pi, -10, 0, 0],
                shape: [8]
            ),
            high: try TensorValue(
                [2.5, 2.5, 10, 10, 2 * .pi, 10, 1, 1],
                shape: [8]
            )
        )
    }

}

extension Gymnazo {
    /// Returns all registered typed environment specifications.
    ///
    /// - Returns: Specifications keyed by stable environment identifier.
    public static func valueRegistry() async -> [String: ValueEnvSpec] {
        await ValueGymnazoRegistry.shared.environmentSpecs()
    }

    /// Returns registered typed environment ids in stable sorted order.
    ///
    /// - Returns: Registered environment identifiers.
    public static func valueIDs() async -> [String] {
        await ValueGymnazoRegistry.shared.ids()
    }

    /// Returns whether a typed environment id is registered.
    ///
    /// - Parameter id: The environment identifier to check.
    /// - Returns: True when the identifier is registered.
    public static func isValueRegistered(_ id: String) async -> Bool {
        await ValueGymnazoRegistry.shared.isRegistered(id)
    }

    /// Registers or replaces a typed environment specification.
    ///
    /// - Parameter spec: The specification to register.
    public static func registerValue(_ spec: ValueEnvSpec) async {
        await ValueGymnazoRegistry.shared.register(spec)
    }

    /// Registers a typed environment for ``Gymnazo/makeValue(_:maxEpisodeSteps:options:)`` and
    /// `Gymnazo.make`.
    ///
    /// `make` adapts the environment with ``ValueEnvAdapter`` and handles `render_mode` itself, so
    /// `entryPoint` never gets that option.
    ///
    /// ```swift
    /// await Gymnazo.registerValue(id: "Balance", maxEpisodeSteps: 500) { _ in
    ///     try CartPoleValueEnvironment()
    /// }
    /// let typed = try await Gymnazo.makeValue("Balance")
    /// let env = try await Gymnazo.make("Balance")
    /// ```
    ///
    /// - Parameters:
    ///   - id: The unique identifier for the environment.
    ///   - displayName: Human-readable name for UI display.
    ///   - description: Description of the environment.
    ///   - category: Environment category for grouping.
    ///   - metadata: Optional rendering metadata.
    ///   - maxEpisodeSteps: Optional maximum steps per episode.
    ///   - rewardThreshold: Optional reward threshold for solving the environment.
    ///   - nondeterministic: Whether the environment is nondeterministic.
    ///   - entryPoint: A closure that creates the environment from options.
    public static func registerValue<Environment: ValueEnvironment>(
        id: String,
        displayName: String? = nil,
        description: String? = nil,
        category: EnvCategory? = nil,
        metadata: EnvMetadata? = nil,
        maxEpisodeSteps: Int? = nil,
        rewardThreshold: Double? = nil,
        nondeterministic: Bool = false,
        entryPoint: @escaping @Sendable (EnvOptions) throws -> Environment
    ) async
    where
        Environment.ObservationSpace: ValueFlatteningSpace,
        Environment.ActionSpace: ValueFlatteningSpace
    {
        await registerValue(
            ValueEnvSpec(
                id: id,
                entryPoint: { AnyValueEnvironment(id: id, try entryPoint($0)) },
                displayName: displayName,
                description: description,
                category: category,
                metadata: metadata,
                maxEpisodeSteps: maxEpisodeSteps,
                rewardThreshold: rewardThreshold,
                nondeterministic: nondeterministic
            ))
        await register(
            id: id,
            displayName: displayName,
            description: description,
            category: category,
            metadata: metadata,
            entryPoint: { options in
                let renderMode = try EnvOptionParser.renderMode(options)
                var options = options
                options["render_mode"] = nil
                return try ValueEnvAdapter(entryPoint(options), renderMode: renderMode)
            },
            maxEpisodeSteps: maxEpisodeSteps,
            rewardThreshold: rewardThreshold,
            nondeterministic: nondeterministic
        )
    }

    /// Creates one actor-owned typed environment by id.
    ///
    /// - Parameters:
    ///   - id: Registered environment identifier.
    ///   - maxEpisodeSteps: Optional override for the episode limit.
    ///   - options: Constructor options passed to the entry point.
    /// - Returns: An actor-owned typed environment.
    /// - Throws: If the id is unregistered or construction fails.
    public static func makeValue(
        _ id: String,
        maxEpisodeSteps: Int? = nil,
        options: EnvOptions = [:]
    ) async throws -> AnyValueEnvironment {
        try await ValueGymnazoRegistry.shared.make(
            id,
            maxEpisodeSteps: maxEpisodeSteps,
            options: options
        )
    }

    /// Creates a typed vector with one actor-owned environment per slot.
    ///
    /// - Parameters:
    ///   - id: Registered environment identifier.
    ///   - numEnvs: Number of environment slots to create.
    ///   - mode: Sequential or actor-owned parallel collection mode.
    ///   - autoresetMode: How completed slots are reset.
    ///   - maxEpisodeSteps: Optional episode limit applied to each slot.
    ///   - options: Constructor options passed to each entry point.
    ///   - maxConcurrency: In ``ValueVectorMode/parallel`` mode, the most slots that reset or
    ///     step at once, like Gymnasium's `AsyncVectorEnv(max_concurrency=...)`. `nil` runs
    ///     them all at once. Sync mode already runs one slot at a time.
    /// - Returns: An actor-owned typed vector environment.
    /// - Throws: If `numEnvs` or `maxConcurrency` is invalid, the id is unregistered,
    ///   or construction fails.
    public static func makeValueVec(
        _ id: String,
        numEnvs: Int,
        mode: ValueVectorMode = .sync,
        autoresetMode: AutoresetMode = .nextStep,
        maxEpisodeSteps: Int? = nil,
        options: EnvOptions = [:],
        maxConcurrency: Int? = nil
    ) async throws -> AnyValueVectorEnvironment {
        guard numEnvs > 0 else {
            throw GymnazoError.invalidNumEnvs(numEnvs)
        }
        _ = try validatedMaxConcurrency(maxConcurrency)
        var environments: [AnyValueEnvironment] = []
        environments.reserveCapacity(numEnvs)
        do {
            for _ in 0..<numEnvs {
                environments.append(
                    try await makeValue(
                        id,
                        maxEpisodeSteps: maxEpisodeSteps,
                        options: options
                    )
                )
            }
            return try AnyValueVectorEnvironment(
                environments: environments,
                mode: mode,
                autoresetMode: autoresetMode,
                maxConcurrency: maxConcurrency
            )
        } catch {
            for environment in environments {
                await environment.close()
            }
            throw error
        }
    }
}
