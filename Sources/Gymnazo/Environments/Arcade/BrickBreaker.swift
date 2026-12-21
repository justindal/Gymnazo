import MLX

/// A paddle-and-ball game where the agent clears a wall of bricks.
///
/// ## Action Space
///
/// | Action | Meaning           |
/// |--------|-------------------|
/// | 0      | Move paddle left  |
/// | 1      | Stay              |
/// | 2      | Move paddle right |
///
/// ## Observation Space
///
/// 45 values: the ball's position (`x`, `y`), its velocity (`x`, `y`, each in `-1...1`), the
/// paddle's center, and one value per brick, row by row from the top (`1` while it stands).
/// Positions run from `0` to `1`, with `y` growing downward.
///
/// ## Rewards
///
/// - `1` for each broken brick
/// - `-1` for losing the ball
///
/// The episode ends when the ball is lost or all 40 bricks are gone. Where the ball meets the
/// paddle sets its angle: the center sends it straight up, the edges up to 60 degrees sideways.
public struct BrickBreaker: Env {
    public let actionSpace: any Space
    public let observationSpace: any Space

    public var spec: EnvSpec?
    public var renderMode: RenderMode?

    private var model = BrickBreakerModel()

    /// Creates the standard Brick Breaker environment.
    ///
    /// - Parameter renderMode: Optional rendering mode.
    public init(renderMode: RenderMode? = nil) {
        self.renderMode = renderMode
        self.actionSpace = Discrete(n: BrickBreakerModel.actionCount)
        self.observationSpace = Box(
            low: MLXArray(BrickBreakerModel.observationLow),
            high: MLXArray([Float](repeating: 1, count: BrickBreakerModel.observationCount))
        )
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        let result = try model.step(action: Int(action.singletonValue(Int32.self)))
        return Step(
            obs: MLXArray(result.observation),
            reward: result.reward,
            terminated: result.terminated,
            truncated: false,
            info: [
                "score": InfoValue(result.score),
                "won": InfoValue(result.won),
            ]
        )
    }

    public mutating func reset(
        seed: UInt64? = nil,
        options: EnvOptions? = nil
    ) throws -> Reset {
        guard options?.isEmpty != false else {
            throw GymnazoError.invalidConfiguration("BrickBreaker does not support reset options.")
        }
        return Reset(
            obs: MLXArray(model.reset(seed: seed)),
            info: ["score": 0, "won": false]
        )
    }

    public func render() throws -> RenderOutput? {
        guard let renderMode else { return nil }
        switch renderMode {
        case .human:
            return .other(currentSnapshot)
        case .rgbArray:
            #if canImport(CoreGraphics)
                guard let image = BrickBreakerRenderer.image(snapshot: currentSnapshot) else {
                    throw GymnazoError.invalidState("BrickBreaker could not create a render frame.")
                }
                return .rgbArray(image)
            #else
                return nil
            #endif
        case .ansi, .statePixels, .rgbArrayList, .depthArray, .depthArrayList:
            return nil
        }
    }

    /// The immutable state used by renderers.
    public var currentSnapshot: BrickBreakerSnapshot {
        model.snapshot
    }
}

/// A render-safe snapshot of a ``BrickBreaker`` episode.
///
/// Positions run from `0` to `1`, with `y` growing downward.
public struct BrickBreakerSnapshot: Sendable, Equatable {
    public let brickRows: Int
    public let brickColumns: Int
    /// Whether each brick still stands, row by row from the top.
    public let bricks: [Bool]
    public let ballX: Double
    public let ballY: Double
    /// The center of the paddle.
    public let paddleX: Double
    public let score: Int
}
