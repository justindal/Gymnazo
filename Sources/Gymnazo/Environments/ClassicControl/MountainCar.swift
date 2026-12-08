import Foundation
import MLX

#if canImport(SwiftUI)
    import SwiftUI
#endif

/// The MountainCar environment from Gymnasium's classic control suite.
///
/// ## Description
///
/// The Mountain Car MDP is a deterministic MDP that consists of a car placed stochastically
/// at the bottom of a sinusoidal valley, with the only possible actions being the accelerations
/// that can be applied to the car in either direction. The goal of the MDP is to strategically
/// accelerate the car to reach the goal state on top of the right hill. There are two versions
/// of the mountain car domain in Gymnazo: one with discrete actions and one with continuous.
/// This version is the one with discrete actions.
///
/// This MDP first appeared in Andrew Moore's PhD Thesis (1990):
/// "Efficient Memory-based Learning for Robot Control", University of Cambridge.
///
/// ## Observation Space
///
/// The observation is an `MLXArray` with shape `(2,)` where the elements correspond to the following:
///
/// | Num | Observation                          | Min   | Max  | Unit         |
/// |-----|--------------------------------------|-------|------|--------------|
/// | 0   | position of the car along the x-axis | -1.2  | 0.6  | position (m) |
/// | 1   | velocity of the car                  | -0.07 | 0.07 | velocity (v) |
///
/// ## Action Space
///
/// There are 3 discrete deterministic actions:
///
/// - 0: Accelerate to the left
/// - 1: Don't accelerate
/// - 2: Accelerate to the right
///
/// ## Transition Dynamics
///
/// Given an action, the mountain car follows the following transition dynamics:
///
/// velocity(t+1) = velocity(t) + (action - 1) * force - cos(3 * position(t)) * gravity
///
/// position(t+1) = position(t) + velocity(t+1)
///
/// where force = 0.001 and gravity = 0.0025. The collisions at either end are inelastic with the velocity
/// set to 0 upon collision with the wall. The position is clipped to the range `[-1.2, 0.6]` and velocity
/// is clipped to the range `[-0.07, 0.07]`.
///
/// ## Rewards
///
/// The goal is to reach the flag placed on top of the right hill as quickly as possible, as such the agent
/// is penalised with a reward of -1 for each timestep.
///
/// ## Starting State
///
/// The position of the car is assigned a uniform random value in `[-0.6, -0.4]`.
/// The starting velocity of the car is always assigned to 0.
///
/// ## Episode End
///
/// The episode ends if either of the following happens:
/// 1. **Termination:** The position of the car is greater than or equal to 0.5 (the goal position on top of the right hill)
/// 2. **Truncation:** The length of the episode is 200.
///
/// ## Arguments
///
/// - `render_mode`: The render mode for visualization. Supported values: `"human"`, `"rgb_array"`, or `nil`.
/// - `goal_velocity`: The minimum velocity required at the goal position to terminate. Default is `0.0`.
///
/// ## Version History
///
/// - v0: Initial version release
public struct MountainCar: Env {
    /// The leftmost position.
    public let minPosition: Float = -1.2
    /// The rightmost position.
    public let maxPosition: Float = 0.6
    /// The largest speed.
    public let maxSpeed: Float = 0.07
    /// The position the car must reach.
    public let goalPosition: Float = 0.5
    /// The velocity the car must have at the goal.
    public let goalVelocity: Float

    /// The force of an accelerate action.
    public let force: Float = 0.001
    /// The gravitational acceleration.
    public let gravity: Float = 0.0025

    /// The current physical state, or `nil` before the first reset.
    public var state: [Float]? = nil

    public let actionSpace: any Space
    public let observationSpace: any Space

    public var spec: EnvSpec? = nil
    public var renderMode: RenderMode? = nil

    private var randomGenerator: SeededGenerator?

    /// Rendering metadata, keyed like Gymnasium's `metadata` dictionary.
    public static var metadata: [String: Any] {
        [
            "render_modes": ["human", "rgb_array"],
            "render_fps": 30,
        ]
    }

    /// Creates the environment.
    ///
    /// - Parameters:
    ///   - renderMode: The render mode, or `nil` for none.
    ///   - goal_velocity: The velocity the car must have at the goal.
    public init(renderMode: RenderMode? = nil, goal_velocity: Float = 0.0) {
        self.renderMode = renderMode
        self.goalVelocity = goal_velocity

        self.actionSpace = Discrete(n: 3)

        let low = MLXArray([minPosition, -maxSpeed] as [Float32])
        let high = MLXArray([maxPosition, maxSpeed] as [Float32])

        self.observationSpace = Box(
            low: low,
            high: high,
            dtype: .float32
        )
    }

    private func toInt(_ action: MLXArray) -> Int {
        Int(action.singletonValue(Int32.self))
    }

    /// Execute one time step within the environment.
    ///
    /// - Parameter action: An action to take (0: left, 1: no push, 2: right).
    /// - Returns: A tuple containing the observation, reward, terminated flag, truncated flag, and info dictionary.
    public mutating func step(_ action: MLXArray) throws -> Step {
        let a = toInt(action)
        guard let currentState = state else {
            throw GymnazoError.stepBeforeReset
        }

        guard a >= 0 && a < 3 else {
            throw GymnazoError.invalidAction("Invalid action: \(a). Must be 0, 1, or 2.")
        }

        var position = currentState[0]
        var velocity = currentState[1]

        velocity += Float(a - 1) * force + cos(3 * position) * (-gravity)
        velocity = min(max(velocity, -maxSpeed), maxSpeed)

        position += velocity
        position = min(max(position, minPosition), maxPosition)

        if position == minPosition && velocity < 0 {
            velocity = 0
        }

        self.state = [position, velocity]

        let terminated = position >= goalPosition && velocity >= goalVelocity

        let reward: Double = -1.0

        return Step(
            obs: MLXArray(self.state!),
            reward: reward,
            terminated: terminated,
            truncated: false,
            info: [:]
        )
    }

    /// Reset the environment to an initial state.
    ///
    /// - Parameters:
    ///   - seed: Optional random seed for reproducibility.
    ///   - options: Optional `low` and `high` bounds for the initial position,
    ///     defaulting to `-0.6` and `-0.4` as in Gymnasium.
    /// - Returns: A tuple containing the initial observation and info dictionary.
    public mutating func reset(seed: UInt64? = nil, options: EnvOptions? = nil) throws -> Reset {
        let bounds = try ResetOptionParser.bounds(options, low: -0.6, high: -0.4)
        if let seed {
            self.randomGenerator = SeededGenerator(seed: seed)
        } else if self.randomGenerator == nil {
            self.randomGenerator = SeededGenerator(seed: UInt64.random(in: 0...UInt64.max))
        }

        let position = randomGenerator!.uniform(in: bounds)
        let velocity: Float = 0.0

        self.state = [position, velocity]

        return Reset(obs: MLXArray(self.state!), info: [:])
    }

    /// Render the environment.
    ///
    /// - Returns: A `MountainCarSnapshot` for human mode, `nil` otherwise.
    public func render() throws -> RenderOutput? {
        guard let mode = renderMode else { return nil }

        switch mode {
        case .human:
            #if canImport(SwiftUI)
                return .other(self.currentSnapshot)
            #else
                return nil
            #endif
        case .rgbArray:
            return .frame(ClassicControlImageRenderer.image(mountainCar: currentSnapshot))
        case .ansi, .statePixels, .rgbArrayList, .depthArray, .depthArrayList:
            return nil
        }
    }

    /// The state needed to draw the current frame.
    public var currentSnapshot: MountainCarSnapshot {
        guard let s = state else { return MountainCarSnapshot.zero }
        let position = s[0]
        let velocity = s[1]
        return MountainCarSnapshot(
            position: position,
            velocity: velocity,
            minPosition: minPosition,
            maxPosition: maxPosition,
            goalPosition: goalPosition
        )
    }

    /// The height of the hill at `position`.
    public static func height(at position: Float) -> Float {
        return sin(3 * position) * 0.45 + 0.55
    }
}

/// The state needed to draw a MountainCar frame.
public struct MountainCarSnapshot: Sendable, Equatable {
    /// The car position.
    public let position: Float
    /// The car velocity.
    public let velocity: Float
    /// The leftmost position.
    public let minPosition: Float
    /// The rightmost position.
    public let maxPosition: Float
    /// The position the car must reach.
    public let goalPosition: Float

    /// A snapshot with the car at rest at the bottom of the valley.
    public static let zero = MountainCarSnapshot(
        position: -0.5,
        velocity: 0,
        minPosition: -1.2,
        maxPosition: 0.6,
        goalPosition: 0.5
    )

    /// The height of the hill at the car.
    public var height: Float {
        MountainCar.height(at: position)
    }

    /// The height of the hill at the goal.
    public var goalHeight: Float {
        MountainCar.height(at: goalPosition)
    }
}
