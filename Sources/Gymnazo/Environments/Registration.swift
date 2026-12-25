/// Keyword options for creating or resetting an environment, like Gymnasium's `**kwargs`.
///
/// ```swift
/// let env = try await Gymnazo.make("LunarLander", options: ["enable_wind": true])
/// ```
public struct EnvOptions: Sendable, ExpressibleByDictionaryLiteral {
    /// The underlying key-value storage.
    public var storage: [String: any Sendable]

    /// Creates options from a dictionary.
    public init(_ storage: [String: any Sendable] = [:]) {
        self.storage = storage
    }

    public init(dictionaryLiteral elements: (String, any Sendable)...) {
        var values: [String: any Sendable] = [:]
        values.reserveCapacity(elements.count)
        for (key, value) in elements {
            values[key] = value
        }
        self.storage = values
    }

    /// Accesses the option stored under a key.
    public subscript(_ key: String) -> (any Sendable)? {
        get { storage[key] }
        set { storage[key] = newValue }
    }

    /// Whether no options are set.
    public var isEmpty: Bool { storage.isEmpty }
    /// The number of options set.
    public var count: Int { storage.count }
}

/// An extra wrapper that ``Gymnazo`` applies when it makes an environment from an ``EnvSpec``.
public struct WrapperSpec: Sendable {
    /// The wrapper's identifier.
    public let id: String
    /// Wraps an environment, given the wrapper's options.
    public let entryPoint: @Sendable (any Env, EnvOptions) throws -> any Env
    /// Options passed to ``entryPoint``.
    public var options: EnvOptions = [:]

    /// Creates a wrapper spec.
    public init(
        id: String,
        entryPoint: @escaping @Sendable (any Env, EnvOptions) throws -> any Env,
        options: EnvOptions = [:]
    ) {
        self.id = id
        self.entryPoint = entryPoint
        self.options = options
    }
}

/// A registered environment: how to create it and which wrappers `make` applies,
/// like Gymnasium's `EnvSpec`.
public struct EnvSpec: Sendable {
    /// Creates an environment from creation options.
    public typealias EntryPoint = @Sendable (EnvOptions) throws -> any Env

    /// The environment identifier, in the form `[namespace/]name[-vN]`.
    public let id: String
    /// Creates the base environment.
    public var entryPoint: EntryPoint

    /// A human-readable name.
    public var displayName: String?
    /// A description of the environment.
    public var description: String?
    /// The group the environment is listed under.
    public var category: EnvCategory?
    /// Rendering metadata, keyed like Gymnasium's `metadata` dictionary.
    public var metadata: EnvMetadata

    /// The episode return at which the environment counts as solved.
    public var rewardThreshold: Double? = nil
    /// Whether the environment is nondeterministic even with a fixed seed.
    public var nondeterministic: Bool = false

    /// The step limit ``TimeLimit`` enforces, or `nil` for none.
    public var maxEpisodeSteps: Int? = nil
    /// Whether `make` wraps the environment in ``OrderEnforcing``.
    public var orderEnforce: Bool = true
    /// Whether `make` skips ``PassiveEnvChecker``.
    public var disableEnvChecker: Bool = false
    /// Whether `make` wraps the environment in ``AutoReset``.
    public var autoreset: Bool = false

    /// Default creation options, merged under the caller's options.
    public var options: EnvOptions = [:]

    /// Wrappers applied after the default ones.
    public var additionalWrappers: [WrapperSpec] = []

    /// The namespace before `/` in ``id``, or `nil`.
    public var namespace: String? {
        if let slashRange = id.range(of: "/") {
            return String(id[..<slashRange.lowerBound])
        }
        return nil
    }

    /// The name in ``id``, without namespace or version.
    public var name: String {
        var namePart = id
        if let slashRange = id.range(of: "/") {
            namePart = String(id[slashRange.upperBound...])
        }
        if let dashRange = namePart.range(of: "-") {
            namePart = String(namePart[..<dashRange.lowerBound])
        }
        return namePart
    }

    /// The version after `-v` in ``id``, or `nil`.
    public var version: Int? {
        if let versionString = id.split(separator: "-").last,
            versionString.starts(with: "v"),
            let v = Int(versionString.dropFirst())
        {
            return v
        }
        return nil
    }

    /// Creates an environment spec.
    public init(
        id: String,
        entryPoint: @escaping EntryPoint,
        displayName: String? = nil,
        description: String? = nil,
        category: EnvCategory? = nil,
        metadata: EnvMetadata? = nil,
        rewardThreshold: Double? = nil,
        nondeterministic: Bool = false,
        maxEpisodeSteps: Int? = nil,
        orderEnforce: Bool = true,
        disableEnvChecker: Bool = false,
        autoreset: Bool = false,
        options: EnvOptions = [:],
        additionalWrappers: [WrapperSpec] = []
    ) {
        self.id = id
        self.entryPoint = entryPoint
        self.displayName = displayName
        self.description = description
        self.category = category
        self.metadata = metadata ?? EnvMetadata.bundled(id: id)
        self.rewardThreshold = rewardThreshold
        self.nondeterministic = nondeterministic
        self.maxEpisodeSteps = maxEpisodeSteps
        self.orderEnforce = orderEnforce
        self.disableEnvChecker = disableEnvChecker
        self.autoreset = autoreset
        self.options = options
        self.additionalWrappers = additionalWrappers
    }
}

extension GymnazoRegistry {
    /// registers every environment bundled with Gymnazo.
    public func registerDefaultEnvironments() {
        registerToyText()
        registerClassicControl()
        registerArcade()
        registerBox2D()
        registerGymnasiumAliases()
    }

    private func registerIfNeeded(
        id: String,
        displayName: String,
        description: String,
        category: EnvCategory,
        entryPoint: @escaping @Sendable (EnvOptions) throws -> any Env,
        maxEpisodeSteps: Int? = nil,
        rewardThreshold: Double? = nil,
        nondeterministic: Bool = false
    ) {
        guard !isRegistered(id) else { return }
        register(
            id: id,
            displayName: displayName,
            description: description,
            category: category,
            entryPoint: entryPoint,
            maxEpisodeSteps: maxEpisodeSteps,
            rewardThreshold: rewardThreshold,
            nondeterministic: nondeterministic
        )
    }

    /// Registers Gymnasium's versioned ids (`CartPole-v1`, `LunarLander-v3`, …) on top of
    /// the bundled environments, with Gymnasium's own options, limits and thresholds.
    private func registerGymnasiumAliases() {
        for alias in GymnasiumAlias.all {
            guard !isRegistered(alias.id), let base = spec(for: alias.base) else { continue }
            var aliasSpec = EnvSpec(
                id: alias.id,
                entryPoint: base.entryPoint,
                displayName: base.displayName,
                description: base.description,
                category: base.category,
                metadata: base.metadata,
                rewardThreshold: alias.rewardThreshold,
                nondeterministic: base.nondeterministic,
                maxEpisodeSteps: alias.maxEpisodeSteps,
                options: base.options.merging(alias.options)
            )
            aliasSpec.orderEnforce = base.orderEnforce
            aliasSpec.disableEnvChecker = base.disableEnvChecker
            aliasSpec.autoreset = base.autoreset
            register(aliasSpec)
        }
    }

    private func registerToyText() {
        registerIfNeeded(
            id: "FrozenLake",
            displayName: "Frozen Lake",
            description: "Navigate a frozen lake from start to goal without falling into holes.",
            category: .toyText,
            entryPoint: { options in
                try RegistrationSupport.createFrozenLake(options: options, defaultMap: "4x4", id: "FrozenLake")
            },
            maxEpisodeSteps: 100,
            rewardThreshold: 0.70
        )

        registerIfNeeded(
            id: "FrozenLake8x8",
            displayName: "Frozen Lake 8x8",
            description:
                "Navigate a larger frozen lake from start to goal without falling into holes.",
            category: .toyText,
            entryPoint: { options in
                try RegistrationSupport.createFrozenLake(
                    options: options, defaultMap: "8x8", id: "FrozenLake8x8")
            },
            maxEpisodeSteps: 200,
            rewardThreshold: 0.85
        )

        registerIfNeeded(
            id: "Blackjack",
            displayName: "Blackjack",
            description: "Play Blackjack against a dealer by learning when to hit or stand.",
            category: .toyText,
            entryPoint: { options in
                try EnvOptionParser.validate(
                    options, supported: ["render_mode", "natural", "sab"], environment: "Blackjack")
                return Blackjack(
                    renderMode: try EnvOptionParser.renderMode(options),
                    natural: try EnvOptionParser.bool(options, "natural", default: false),
                    sab: try EnvOptionParser.bool(options, "sab", default: false)
                )
            }
        )

        registerIfNeeded(
            id: "Taxi",
            displayName: "Taxi",
            description:
                "Navigate a taxi to pick up and drop off passengers at designated locations.",
            category: .toyText,
            entryPoint: { options in
                try EnvOptionParser.validate(
                    options,
                    supported: [
                        "render_mode", "is_rainy", "fickle_passenger",
                        "rainy_probability", "fickle_probability",
                    ],
                    environment: "Taxi"
                )
                return Taxi(
                    renderMode: try EnvOptionParser.renderMode(options),
                    isRainy: try EnvOptionParser.bool(options, "is_rainy", default: false),
                    ficklePassenger: try EnvOptionParser.bool(
                        options, "fickle_passenger", default: false),
                    rainyProbability: try EnvOptionParser.probability(
                        options, "rainy_probability", default: 0.8),
                    fickleProbability: try EnvOptionParser.probability(
                        options, "fickle_probability", default: 0.3)
                )
            },
            maxEpisodeSteps: 200,
            rewardThreshold: 8
        )

        registerIfNeeded(
            id: "CliffWalking",
            displayName: "Cliff Walking",
            description: "Reach the end while avoiding falling off the cliff.",
            category: .toyText,
            entryPoint: { options in
                try EnvOptionParser.validate(
                    options, supported: ["render_mode", "is_slippery"], environment: "CliffWalking")
                return CliffWalking(
                    renderMode: try EnvOptionParser.renderMode(options),
                    isSlippery: try EnvOptionParser.bool(options, "is_slippery", default: false)
                )
            },
            maxEpisodeSteps: 200
        )

        registerIfNeeded(
            id: "KeyDoor",
            displayName: "Key and Door",
            description: "Fetch the key to unlock the door, then reach the goal.",
            category: .toyText,
            entryPoint: { options in
                try EnvOptionParser.validate(
                    options, supported: ["render_mode", "size", "key_reward"], environment: "KeyDoor")
                return try KeyDoor(
                    renderMode: try EnvOptionParser.renderMode(options),
                    size: try EnvOptionParser.int(options, "size", default: 8),
                    keyReward: try EnvOptionParser.double(options, "key_reward", default: 0)
                )
            },
            maxEpisodeSteps: 200
        )
    }

    private func registerClassicControl() {
        registerIfNeeded(
            id: "CartPole",
            displayName: "Cart Pole",
            description: "Balance a pole on a moving cart by applying left or right forces.",
            category: .classicControl,
            entryPoint: { options in
                try EnvOptionParser.validate(
                    options, supported: ["render_mode", "sutton_barto_reward"], environment: "CartPole")
                return CartPole(
                    renderMode: try EnvOptionParser.renderMode(options),
                    suttonBartoReward: try EnvOptionParser.bool(
                        options, "sutton_barto_reward", default: false)
                )
            },
            maxEpisodeSteps: 500,
            rewardThreshold: 475
        )

        registerIfNeeded(
            id: "MountainCar",
            displayName: "Mountain Car",
            description: "Drive a car up a steep hill using momentum.",
            category: .classicControl,
            entryPoint: { options in
                try EnvOptionParser.validate(
                    options, supported: ["render_mode", "goal_velocity"], environment: "MountainCar")
                return MountainCar(
                    renderMode: try EnvOptionParser.renderMode(options),
                    goal_velocity: try EnvOptionParser.float(options, "goal_velocity", default: 0)
                )
            },
            maxEpisodeSteps: 200,
            rewardThreshold: -110
        )

        registerIfNeeded(
            id: "MountainCarContinuous",
            displayName: "Mountain Car Continuous",
            description: "Drive a car up a steep hill using continuous force.",
            category: .classicControl,
            entryPoint: { options in
                try EnvOptionParser.validate(
                    options,
                    supported: ["render_mode", "goal_velocity"],
                    environment: "MountainCarContinuous"
                )
                return MountainCarContinuous(
                    renderMode: try EnvOptionParser.renderMode(options),
                    goal_velocity: try EnvOptionParser.float(options, "goal_velocity", default: 0)
                )
            },
            maxEpisodeSteps: 999,
            rewardThreshold: 90
        )

        registerIfNeeded(
            id: "Acrobot",
            displayName: "Acrobot",
            description: "Swing a two-link robotic arm to reach target height.",
            category: .classicControl,
            entryPoint: { options in
                try EnvOptionParser.validate(
                    options,
                    supported: ["render_mode", "torque_noise_max", "book_or_nips"],
                    environment: "Acrobot"
                )
                let mode = try EnvOptionParser.string(options, "book_or_nips", default: "book")
                guard mode == "book" || mode == "nips" else {
                    throw GymnazoError.invalidConfiguration("book_or_nips must be book or nips.")
                }
                var acrobot = Acrobot(
                    renderMode: try EnvOptionParser.renderMode(options),
                    torque_noise_max: try EnvOptionParser.float(
                        options, "torque_noise_max", default: 0)
                )
                acrobot.bookOrNips = mode
                return acrobot
            },
            maxEpisodeSteps: 500,
            rewardThreshold: -100
        )

        registerIfNeeded(
            id: "Pendulum",
            displayName: "Pendulum",
            description: "Swing up and balance an inverted pendulum using torque.",
            category: .classicControl,
            entryPoint: { options in
                try EnvOptionParser.validate(
                    options, supported: ["render_mode", "g"], environment: "Pendulum")
                return Pendulum(
                    renderMode: try EnvOptionParser.renderMode(options),
                    g: try EnvOptionParser.float(options, "g", default: 10)
                )
            },
            maxEpisodeSteps: 200
        )

        registerIfNeeded(
            id: "Drone",
            displayName: "Drone",
            description: "Fly a drone with two rotors to a target and hold it there.",
            category: .classicControl,
            entryPoint: { options in
                try EnvOptionParser.validate(
                    options,
                    supported: ["render_mode", "enable_wind", "wind_power", "moving_target"],
                    environment: "Drone"
                )
                return try Drone(
                    renderMode: try EnvOptionParser.renderMode(options),
                    enableWind: try EnvOptionParser.bool(options, "enable_wind", default: false),
                    windPower: try EnvOptionParser.double(options, "wind_power", default: 1),
                    movingTarget: try EnvOptionParser.bool(options, "moving_target", default: false)
                )
            },
            maxEpisodeSteps: 250
        )
    }

    private func registerArcade() {
        registerIfNeeded(
            id: "BrickBreaker",
            displayName: "Brick Breaker",
            description: "Bounce a ball off the paddle to clear a wall of bricks.",
            category: .arcade,
            entryPoint: { options in
                try EnvOptionParser.validate(
                    options, supported: ["render_mode"], environment: "BrickBreaker")
                return BrickBreaker(renderMode: try EnvOptionParser.renderMode(options))
            },
            maxEpisodeSteps: 2_000
        )

        registerIfNeeded(
            id: "MetroRunner-v0",
            displayName: "Metro Run",
            description: "Dodge trains and barriers in a three-lane runner approximation.",
            category: .arcade,
            entryPoint: { options in
                try MetroRunner(
                    renderMode: try EnvOptionParser.renderMode(options),
                    config: MetroRunnerConfig.from(options: options)
                )
            }
        )

        registerIfNeeded(
            id: "FlappyBird",
            displayName: "Flappy Bird",
            description: "Fly through moving pipe gaps by choosing when to flap.",
            category: .arcade,
            entryPoint: { options in
                try EnvOptionParser.validate(options, supported: ["render_mode"], environment: "FlappyBird")
                return FlappyBird(renderMode: try EnvOptionParser.renderMode(options))
            },
            maxEpisodeSteps: 10_000
        )

        registerIfNeeded(
            id: "Snake",
            displayName: "Snake",
            description: "Grow a snake by collecting food without hitting walls or its body.",
            category: .arcade,
            entryPoint: { options in
                try EnvOptionParser.validate(options, supported: ["render_mode"], environment: "Snake")
                return Snake(renderMode: try EnvOptionParser.renderMode(options))
            },
            maxEpisodeSteps: 1_000
        )

        registerIfNeeded(
            id: "Minesweeper",
            displayName: "Minesweeper",
            description: "Open every safe cell of a board without opening a mine.",
            category: .arcade,
            entryPoint: { options in
                try EnvOptionParser.validate(
                    options, supported: ["render_mode", "width", "height", "mines"],
                    environment: "Minesweeper")
                return try Minesweeper(
                    renderMode: try EnvOptionParser.renderMode(options),
                    width: try EnvOptionParser.int(options, "width", default: 5),
                    height: try EnvOptionParser.int(options, "height", default: 5),
                    mines: try EnvOptionParser.int(options, "mines", default: 3)
                )
            },
            maxEpisodeSteps: 1_000
        )

        registerIfNeeded(
            id: "2048",
            displayName: "2048",
            description: "Combine matching tiles to reach the highest possible value.",
            category: .arcade,
            entryPoint: { options in
                try EnvOptionParser.validate(options, supported: ["render_mode"], environment: "2048")
                return TwentyFortyEight(renderMode: try EnvOptionParser.renderMode(options))
            },
            maxEpisodeSteps: 10_000
        )

        registerIfNeeded(
            id: "FallingBlocks",
            displayName: "Falling Blocks",
            description: "Place falling pieces so that they fill and clear whole lines.",
            category: .arcade,
            entryPoint: { options in
                try EnvOptionParser.validate(
                    options, supported: ["render_mode", "width", "height", "observes_board"],
                    environment: "FallingBlocks")
                return try FallingBlocks(
                    renderMode: try EnvOptionParser.renderMode(options),
                    width: try EnvOptionParser.int(options, "width", default: 6),
                    height: try EnvOptionParser.int(options, "height", default: 12),
                    observesBoard: try EnvOptionParser.bool(
                        options, "observes_board", default: false)
                )
            },
            maxEpisodeSteps: 1_000
        )
    }

    private func registerBox2D() {
        registerIfNeeded(
            id: "LunarLander",
            displayName: "Lunar Lander",
            description: "Safely land a rocket on the moon by controlling thrusters.",
            category: .box2D,
            entryPoint: { options in
                try RegistrationSupport.createLunarLander(
                    options: options, continuousDefault: false, id: "LunarLander")
            },
            maxEpisodeSteps: 1000,
            rewardThreshold: 200
        )

        registerIfNeeded(
            id: "LunarLanderContinuous",
            displayName: "Lunar Lander Continuous",
            description: "Safely land a rocket on the moon using continuous thrust control.",
            category: .box2D,
            entryPoint: { options in
                try RegistrationSupport.createLunarLander(
                    options: options, continuousDefault: true, id: "LunarLanderContinuous")
            },
            maxEpisodeSteps: 1000,
            rewardThreshold: 200
        )

        registerIfNeeded(
            id: "CarRacing",
            displayName: "Car Racing",
            description: "Race a car around a generated track using continuous controls.",
            category: .box2D,
            entryPoint: { options in
                try RegistrationSupport.createCarRacing(
                    options: options, continuousDefault: true, id: "CarRacing")
            },
            maxEpisodeSteps: 1000,
            rewardThreshold: 900
        )

        registerIfNeeded(
            id: "CarRacingDiscrete",
            displayName: "Car Racing Discrete",
            description: "Race a car around a generated track using discrete controls.",
            category: .box2D,
            entryPoint: { options in
                try RegistrationSupport.createCarRacing(
                    options: options, continuousDefault: false, id: "CarRacingDiscrete")
            },
            maxEpisodeSteps: 1000,
            rewardThreshold: 900
        )
    }
}

private enum RegistrationSupport {
    static func createFrozenLake(options: EnvOptions, defaultMap: String, id: String) throws -> FrozenLake {
        try EnvOptionParser.validate(
            options,
            supported: [
                "render_mode", "desc", "map_name", "is_slippery", "success_rate", "reward_schedule",
            ],
            environment: id
        )
        return try FrozenLake(
            renderMode: try EnvOptionParser.renderMode(options),
            desc: try EnvOptionParser.stringArray(options, "desc"),
            map_name: try EnvOptionParser.string(options, "map_name", default: defaultMap),
            isSlippery: try EnvOptionParser.bool(options, "is_slippery", default: true),
            successRate: Float(try EnvOptionParser.probability(options, "success_rate", default: 1.0 / 3.0)),
            rewardSchedule: try EnvOptionParser.rewardSchedule(options)
        )
    }

    /// Builds LunarLander or LunarLanderContinuous. Gymnasium's `continuous` option picks
    /// the variant, so `LunarLander` with `continuous: true` matches `LunarLanderContinuous`.
    static func createLunarLander(
        options: EnvOptions,
        continuousDefault: Bool,
        id: String
    ) throws -> any Env {
        try EnvOptionParser.validate(
            options,
            supported: [
                "render_mode", "continuous", "gravity", "enable_wind", "wind_power",
                "turbulence_power",
            ],
            environment: id
        )
        let renderMode = try EnvOptionParser.renderMode(options)
        let gravity = try EnvOptionParser.float(options, "gravity", default: -10.0)
        let enableWind = try EnvOptionParser.bool(options, "enable_wind", default: false)
        let windPower = try EnvOptionParser.float(options, "wind_power", default: 15.0)
        let turbulencePower = try EnvOptionParser.float(options, "turbulence_power", default: 1.5)
        if try EnvOptionParser.bool(options, "continuous", default: continuousDefault) {
            return try LunarLanderContinuous(
                renderMode: renderMode,
                gravity: gravity,
                enableWind: enableWind,
                windPower: windPower,
                turbulencePower: turbulencePower
            )
        }
        return try LunarLander(
            renderMode: renderMode,
            gravity: gravity,
            enableWind: enableWind,
            windPower: windPower,
            turbulencePower: turbulencePower
        )
    }

    /// Builds CarRacing or CarRacingDiscrete. Gymnasium's `continuous: false` selects the
    /// five-action variant.
    static func createCarRacing(
        options: EnvOptions,
        continuousDefault: Bool,
        id: String
    ) throws -> any Env {
        try EnvOptionParser.validate(
            options,
            supported: ["render_mode", "continuous", "lap_complete_percent", "domain_randomize"],
            environment: id
        )
        let renderMode = try EnvOptionParser.renderMode(options)
        let lapCompletePercent = Float(
            try EnvOptionParser.probability(options, "lap_complete_percent", default: 0.95))
        let domainRandomize = try EnvOptionParser.bool(options, "domain_randomize", default: false)
        if try EnvOptionParser.bool(options, "continuous", default: continuousDefault) {
            return CarRacing(
                renderMode: renderMode,
                lapCompletePercent: lapCompletePercent,
                domainRandomize: domainRandomize
            )
        }
        return CarRacingDiscrete(
            renderMode: renderMode,
            lapCompletePercent: lapCompletePercent,
            domainRandomize: domainRandomize
        )
    }
}
