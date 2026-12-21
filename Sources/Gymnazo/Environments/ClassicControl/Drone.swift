import MLX

/// A drone with two rotors, seen from the side, that must fly to a target and hold there.
///
/// ## Action Space
///
/// Two values in `-1...1`, one command for the left rotor and one for the right. `0` on both
/// gives exactly the thrust that balances gravity. Raising one side tilts the drone, and a
/// tilted drone accelerates sideways. Commands outside the range are clipped.
///
/// ## Observation Space
///
/// Nine values, each scaled to `-1...1`:
///
/// | Index | Value                           | Unscaled range |
/// |-------|---------------------------------|----------------|
/// | 0, 1  | Position (`x`, `y`)             | ±2 m           |
/// | 2, 3  | Velocity (`x`, `y`), clipped    | ±5 m/s         |
/// | 4, 5  | Sine and cosine of the tilt     | ±1             |
/// | 6     | Angular velocity, clipped       | ±10 rad/s      |
/// | 7, 8  | Offset to the target (`x`, `y`) | ±4 m           |
///
/// ## Rewards
///
/// Up to `1` per step at the target, falling to `0` two meters away, minus small costs for
/// tilting and for thrust away from hover. Leaving the 4-by-4 m arena or tilting past 90 degrees
/// is a crash: it gives `-10` and ends the episode.
public struct Drone: Env {
    public let actionSpace: any Space
    public let observationSpace: any Space

    public var spec: EnvSpec?
    public var renderMode: RenderMode?

    private var model: DroneModel

    /// Creates a drone environment.
    ///
    /// - Parameters:
    ///   - renderMode: Optional rendering mode.
    ///   - enableWind: Whether sideways gusts push the drone.
    ///   - windPower: The strongest gust, in meters per second squared.
    ///   - movingTarget: Whether the target circles around its starting area.
    /// - Throws: If the wind power is negative or not finite.
    public init(
        renderMode: RenderMode? = nil,
        enableWind: Bool = false,
        windPower: Double = 1,
        movingTarget: Bool = false
    ) throws {
        self.renderMode = renderMode
        self.model = try DroneModel(
            enableWind: enableWind,
            windPower: windPower,
            movingTarget: movingTarget
        )
        self.actionSpace = Box(low: -1, high: 1, shape: [DroneModel.actionCount])
        self.observationSpace = Box(low: -1, high: 1, shape: [DroneModel.observationCount])
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        let commands = action.asType(.float32).reshaped([-1]).asArray(Float.self)
        let result = try model.step(action: commands)
        return Step(
            obs: MLXArray(result.observation),
            reward: result.reward,
            terminated: result.terminated,
            truncated: false,
            info: ["distance": InfoValue(result.distance)]
        )
    }

    public mutating func reset(
        seed: UInt64? = nil,
        options: EnvOptions? = nil
    ) throws -> Reset {
        guard options?.isEmpty != false else {
            throw GymnazoError.invalidConfiguration("Drone does not support reset options.")
        }
        let observation = model.reset(seed: seed)
        return Reset(
            obs: MLXArray(observation),
            info: ["distance": InfoValue(model.targetDistance)]
        )
    }

    public func render() throws -> RenderOutput? {
        guard let renderMode else { return nil }
        switch renderMode {
        case .human:
            return .other(currentSnapshot)
        case .rgbArray:
            #if canImport(CoreGraphics)
                guard let image = DroneRenderer.image(snapshot: currentSnapshot) else {
                    throw GymnazoError.invalidState("Drone could not create a render frame.")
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
    public var currentSnapshot: DroneSnapshot {
        model.snapshot
    }
}

/// A render-safe snapshot of a ``Drone`` episode, in meters from the arena's center.
public struct DroneSnapshot: Sendable, Equatable {
    public let x: Double
    public let y: Double
    /// Tilt in radians, counterclockwise.
    public let angle: Double
    public let targetX: Double
    public let targetY: Double
    /// The last command for each rotor, from `-1` to `1`.
    public let leftCommand: Double
    public let rightCommand: Double
    /// The distance from the arena's center to each edge.
    public let arenaHalfWidth: Double
}
