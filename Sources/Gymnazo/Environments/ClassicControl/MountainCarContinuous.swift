import Foundation
import MLX

#if canImport(SwiftUI)
    import SwiftUI
#endif

/// The MountainCarContinuous environment from Gymnasium's classic control suite.
///
/// ## Description
///
/// The Mountain Car MDP is a deterministic MDP that consists of a car placed stochastically
/// at the bottom of a sinusoidal valley, with the only possible actions being the accelerations
/// that can be applied to the car in either direction. The goal of the MDP is to strategically
/// accelerate the car to reach the goal state on top of the right hill. There are two versions
/// of the mountain car domain in Gymnazo: one with discrete actions and one with continuous.
/// This version is the one with continuous actions.
///
/// This MDP first appeared in Andrew Moore's PhD Thesis (1990):
/// "Efficient Memory-based Learning for Robot Control", University of Cambridge.
///
/// ## Observation Space
///
/// The observation is an `MLXArray` with shape `(2,)` where the elements correspond to the following:
///
/// | Num | Observation                          | Min   | Max  | Unit          |
/// |-----|--------------------------------------|-------|------|---------------|
/// | 0   | position of the car along the x-axis | -1.2  | 0.6  | position (m)  |
/// | 1   | velocity of the car                  | -0.07 | 0.07 | velocity (v)  |
///
/// ## Action Space
///
/// The action is an `MLXArray` with shape `(1,)`, representing the directional force applied on the car.
/// The action is clipped in the range `[-1, 1]` and multiplied by a power of 0.0015.
///
/// ## Transition Dynamics
///
/// Given an action, the mountain car follows the following transition dynamics:
///
/// velocity(t+1) = velocity(t) + force * power - 0.0025 * cos(3 * position(t))
///
/// position(t+1) = position(t) + velocity(t+1)
///
/// where force is the action clipped to the range `[-1, 1]` and power is a constant 0.0015.
/// The collisions at either end are inelastic with the velocity set to 0 upon collision with the wall.
/// The position is clipped to the range `[-1.2, 0.6]` and velocity is clipped to the range `[-0.07, 0.07]`.
///
/// ## Rewards
///
/// A negative reward of -0.1 * action² is received at each timestep to penalise for taking actions of
/// large magnitude. If the mountain car reaches the goal then a positive reward of +100 is added to
/// the negative reward for that timestep.
///
/// ## Starting State
///
/// The position of the car is assigned a uniform random value in `[-0.6, -0.4]`.
/// The starting velocity of the car is always assigned to 0.
///
/// ## Episode End
///
/// The episode ends if either of the following happens:
/// 1. **Termination:** The position of the car is greater than or equal to 0.45 (the goal position on top of the right hill)
/// 2. **Truncation:** The length of the episode is 999.
///
/// ## Arguments
///
/// - `render_mode`: The render mode for visualization. Supported values: `"human"`, `"rgb_array"`, or `nil`.
/// - `goal_velocity`: The minimum velocity required at the goal position to terminate. Default is `0.0`.
///
/// ## Version History
///
/// - v0: Initial version release
public struct MountainCarContinuous: Env {
    /// The leftmost position.
    public let minPosition: Float = -1.2
    /// The rightmost position.
    public let maxPosition: Float = 0.6
    /// The largest speed.
    public let maxSpeed: Float = 0.07
    /// The position the car must reach.
    public let goalPosition: Float = 0.45
    /// The velocity the car must have at the goal.
    public let goalVelocity: Float

    /// The force scale of an action.
    public let power: Float = 0.0015
    /// The gravitational acceleration.
    public let gravity: Float = 0.0025

    /// The current physical state, or `nil` before the first reset.
    public private(set) var state: (position: Float, velocity: Float)? = nil

    public let actionSpace: any Space
    public let observationSpace: any Space

    public var spec: EnvSpec? = nil
    public var renderMode: RenderMode? = nil

    private var generator: SeededGenerator?
    private var lastForce: Float? = nil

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

        self.actionSpace = Box(
            low: MLXArray([-1.0] as [Float32]),
            high: MLXArray([1.0] as [Float32]),
            dtype: .float32
        )

        let low = MLXArray([minPosition, -maxSpeed] as [Float32])
        let high = MLXArray([maxPosition, maxSpeed] as [Float32])

        self.observationSpace = Box(
            low: low,
            high: high,
            dtype: .float32
        )
    }

    /// Execute one time step within the environment.
    ///
    /// - Parameter action: An `MLXArray` with shape `(1,)` representing the force to apply (clipped to `[-1, 1]`).
    /// - Returns: A tuple containing the observation, reward, terminated flag, truncated flag, and info dictionary.
    public mutating func step(_ action: MLXArray) throws -> Step {
        guard var currentState = state else {
            throw GymnazoError.stepBeforeReset
        }

        let force = min(max(action.singletonValue(Float.self), -1.0), 1.0)
        lastForce = force

        currentState.velocity += force * power + cos(3 * currentState.position) * (-gravity)
        currentState.velocity = min(max(currentState.velocity, -maxSpeed), maxSpeed)

        currentState.position += currentState.velocity
        currentState.position = min(max(currentState.position, minPosition), maxPosition)

        if currentState.position == minPosition && currentState.velocity < 0 {
            currentState.velocity = 0
        }

        state = currentState

        let terminated =
            currentState.position >= goalPosition && currentState.velocity >= goalVelocity

        var reward: Double = terminated ? 100.0 : 0.0
        reward -= Double(force * force) * 0.1

        return Step(
            obs: observation,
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
            generator = SeededGenerator(seed: seed)
        } else if generator == nil {
            generator = SeededGenerator(seed: UInt64.random(in: 0...UInt64.max))
        }
        guard var generator else {
            throw GymnazoError.invalidState("Random generator is unavailable")
        }
        let position = generator.uniform(in: bounds)
        self.generator = generator
        state = (position: position, velocity: 0.0)
        lastForce = nil

        return Reset(obs: observation, info: [:])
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
        guard let state else { return MountainCarSnapshot.zero }
        return MountainCarSnapshot(
            position: state.position,
            velocity: state.velocity,
            minPosition: minPosition,
            maxPosition: maxPosition,
            goalPosition: goalPosition
        )
    }

    private var observation: MLXArray {
        guard let state else { return MLXArray([0.0, 0.0] as [Float32]) }
        return MLXArray([state.position, state.velocity] as [Float32])
    }

    /// The height of the hill at `position`.
    public static func height(at position: Float) -> Float {
        sin(3 * position) * 0.45 + 0.55
    }
}
