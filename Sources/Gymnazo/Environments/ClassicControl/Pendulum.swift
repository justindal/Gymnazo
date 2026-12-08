import Foundation
import MLX

#if canImport(SwiftUI)
    import SwiftUI
#endif

/// A snapshot of the Pendulum state for serialization/debugging.
public struct PendulumSnapshot: Equatable, Sendable {
    /// The pendulum angle, in radians.
    public let theta: Float
    /// The angular velocity.
    public let thetaDot: Float
    /// The last applied torque, or `nil` before the first step.
    public let torque: Float?

    /// Creates a snapshot.
    public init(theta: Float, thetaDot: Float, torque: Float? = nil) {
        self.theta = theta
        self.thetaDot = thetaDot
        self.torque = torque
    }

    /// A snapshot with the pendulum upright and still.
    public static var zero: PendulumSnapshot {
        PendulumSnapshot(theta: 0, thetaDot: 0, torque: nil)
    }
}

/// The Pendulum environment from Gymnasium's classic control suite.
///
/// ## Description
///
/// The inverted pendulum swingup problem is based on the classic problem in control theory.
/// The system consists of a pendulum attached at one end to a fixed point, and the other end
/// being free. The pendulum starts in a random position and the goal is to apply torque on
/// the free end to swing it into an upright position, with its center of gravity right above
/// the fixed point.
///
/// ## Observation Space
///
/// The observation is an `MLXArray` with shape `(3,)` where the elements correspond to:
///
/// | Num | Observation                  | Min  | Max  |
/// |-----|------------------------------|------|------|
/// | 0   | cos(θ)                       | -1.0 | 1.0  |
/// | 1   | sin(θ)                       | -1.0 | 1.0  |
/// | 2   | Angular velocity (θ̇)         | -8.0 | 8.0  |
///
/// ## Action Space
///
/// The action is an `MLXArray` with shape `(1,)` representing the torque applied to the pendulum.
/// The torque is clipped to the range `[-2.0, 2.0]`.
///
/// ## Rewards
///
/// The reward is calculated as: `-(θ² + 0.1 * θ̇² + 0.001 * τ²)`
/// where θ is normalized to `[-π, π]`, θ̇ is the angular velocity, and τ is the applied torque.
///
/// The reward is 0 when the pendulum is upright with zero velocity and zero torque.
/// The minimum reward is approximately -16.27.
///
/// ## Starting State
///
/// The starting state is a random angle θ in `[-π, π]` and random angular velocity θ̇ in `[-1, 1]`.
///
/// ## Episode End
///
/// The episode does not terminate naturally. It is truncated after 200 time steps
/// by the `TimeLimit` wrapper applied during registration.
///
/// ## Arguments
///
/// - `render_mode`: The render mode for visualization. Supported: `"human"`, `"rgb_array"`, or `nil`.
/// - `g`: Gravitational acceleration. Default is `10.0`.
public struct Pendulum: Env {
    /// The largest speed.
    public let maxSpeed: Float = 8.0
    /// The largest torque.
    public let maxTorque: Float = 2.0
    /// The simulation time step in seconds.
    public let dt: Float = 0.05
    /// The gravitational acceleration.
    public let g: Float
    /// The mass of the pendulum.
    public let m: Float = 1.0
    /// The length of the pendulum.
    public let l: Float = 1.0

    /// The current physical state, or `nil` before the first reset.
    public private(set) var state: (theta: Float, thetaDot: Float)? = nil

    public let actionSpace: any Space
    public let observationSpace: any Space

    public var spec: EnvSpec? = nil
    public var renderMode: RenderMode? = nil

    private var generator: SeededGenerator?
    private var lastTorque: Float? = nil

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
    ///   - g: The gravitational acceleration.
    public init(renderMode: RenderMode? = nil, g: Float = 10.0) {
        self.renderMode = renderMode
        self.g = g

        self.actionSpace = Box(
            low: MLXArray([-maxTorque] as [Float32]),
            high: MLXArray([maxTorque] as [Float32]),
            dtype: .float32
        )

        let high = MLXArray([1.0, 1.0, maxSpeed] as [Float32])
        self.observationSpace = Box(
            low: -high,
            high: high,
            dtype: .float32
        )
    }

    public mutating func step(_ action: MLXArray) throws -> Step {
        guard let currentState = state else {
            throw GymnazoError.stepBeforeReset
        }

        let theta = currentState.theta
        let thetaDot = currentState.thetaDot

        var torque = action.singletonValue(Float.self)
        torque = clip(torque, min: -maxTorque, max: maxTorque)
        lastTorque = torque

        let costs =
            angleNormalize(theta) * angleNormalize(theta)
            + 0.1 * thetaDot * thetaDot
            + 0.001 * torque * torque

        let newThetaDot =
            thetaDot + (3 * g / (2 * l) * sin(theta) + 3.0 / (m * l * l) * torque) * dt
        let clippedThetaDot = clip(newThetaDot, min: -maxSpeed, max: maxSpeed)
        let newTheta = theta + clippedThetaDot * dt

        state = (theta: newTheta, thetaDot: clippedThetaDot)

        let observation = try getObservation()
        let reward = Double(-costs)

        return Step(
            obs: observation,
            reward: reward,
            terminated: false,
            truncated: false,
            info: [:]
        )
    }

    public mutating func reset(seed: UInt64? = nil, options: EnvOptions? = nil) throws -> Reset {
        let xInit = try ResetOptionParser.halfWidth(options, "x_init", default: .pi)
        let yInit = try ResetOptionParser.halfWidth(options, "y_init", default: 1.0)
        if let seed = seed {
            generator = SeededGenerator(seed: seed)
        } else if generator == nil {
            generator = SeededGenerator(seed: UInt64.random(in: 0..<UInt64.max))
        }

        guard var generator else {
            throw GymnazoError.invalidState("Random generator is unavailable")
        }
        let theta = generator.uniform(in: -xInit...xInit)
        let thetaDot = generator.uniform(in: -yInit...yInit)
        self.generator = generator

        state = (theta: theta, thetaDot: thetaDot)
        lastTorque = nil

        return Reset(obs: try getObservation(), info: [:])
    }

    @discardableResult
    public func render() throws -> RenderOutput? {
        guard let mode = renderMode else { return nil }

        switch mode {
        case .human:
            #if canImport(SwiftUI)
                if let snapshot = self.currentSnapshot {
                    return .other(snapshot)
                }
                return nil
            #else
                return nil
            #endif
        case .rgbArray:
            return .frame(
                ClassicControlImageRenderer.image(
                    pendulum: currentSnapshot ?? .zero,
                    maxTorque: maxTorque
                )
            )
        case .ansi, .statePixels, .rgbArrayList, .depthArray, .depthArrayList:
            return nil
        }
    }

    public var unwrapped: any Env { self }

    /// The state needed to draw the current frame.
    public var currentSnapshot: PendulumSnapshot? {
        guard let state = state else { return nil }
        return PendulumSnapshot(theta: state.theta, thetaDot: state.thetaDot, torque: lastTorque)
    }

    private func getObservation() throws -> MLXArray {
        guard let state = state else {
            throw GymnazoError.invalidState("State is nil - call reset() first")
        }
        return MLXArray([cos(state.theta), sin(state.theta), state.thetaDot] as [Float32])
    }

    private func angleNormalize(_ x: Float) -> Float {
        let twoPi = 2 * Float.pi
        return ((x + Float.pi).truncatingRemainder(dividingBy: twoPi) + twoPi)
            .truncatingRemainder(dividingBy: twoPi) - Float.pi
    }

    private func clip(_ value: Float, min minVal: Float, max maxVal: Float) -> Float {
        Swift.min(Swift.max(value, minVal), maxVal)
    }

}

#if canImport(SwiftUI)
    /// A SwiftUI view that draws a Pendulum snapshot.
    public struct PendulumView: View {
        let snapshot: PendulumSnapshot?

        private let viewSize: CGFloat = 400
        private let pendulumLength: CGFloat = 150
        private let bobRadius: CGFloat = 20
        private let pivotRadius: CGFloat = 8

        /// Creates a view of `snapshot`, or of an empty scene when it is `nil`.
        public init(snapshot: PendulumSnapshot?) {
            self.snapshot = snapshot
        }

        public var body: some View {
            Canvas { context, size in
                let center = CGPoint(x: size.width / 2, y: size.height / 2)

                let rangePath = Path(
                    ellipseIn: CGRect(
                        x: center.x - pendulumLength,
                        y: center.y - pendulumLength,
                        width: pendulumLength * 2,
                        height: pendulumLength * 2
                    ))
                context.stroke(rangePath, with: .color(.gray.opacity(0.3)), lineWidth: 1)

                let theta = CGFloat(snapshot?.theta ?? Float.pi)

                let bobX = center.x + pendulumLength * sin(theta)
                let bobY = center.y - pendulumLength * cos(theta)
                let bobCenter = CGPoint(x: bobX, y: bobY)

                var rodPath = Path()
                rodPath.move(to: center)
                rodPath.addLine(to: bobCenter)
                context.stroke(
                    rodPath, with: .color(.brown), style: StrokeStyle(lineWidth: 6, lineCap: .round)
                )

                let bobRect = CGRect(
                    x: bobCenter.x - bobRadius,
                    y: bobCenter.y - bobRadius,
                    width: bobRadius * 2,
                    height: bobRadius * 2
                )
                context.fill(Path(ellipseIn: bobRect), with: .color(.red))
                context.stroke(Path(ellipseIn: bobRect), with: .color(.gray), lineWidth: 2)

                let pivotRect = CGRect(
                    x: center.x - pivotRadius,
                    y: center.y - pivotRadius,
                    width: pivotRadius * 2,
                    height: pivotRadius * 2
                )
                context.fill(Path(ellipseIn: pivotRect), with: .color(.gray))

                if let torque = snapshot?.torque {
                    let indicatorY = size.height - 30
                    let indicatorWidth = CGFloat(abs(torque) / 2.0) * 100
                    let indicatorColor: Color = torque > 0 ? .green : .orange

                    let indicatorRect = CGRect(
                        x: center.x - indicatorWidth / 2,
                        y: indicatorY - 5,
                        width: indicatorWidth,
                        height: 10
                    )
                    context.fill(
                        Path(roundedRect: indicatorRect, cornerRadius: 3),
                        with: .color(indicatorColor))

                    var arrowPath = Path()
                    if torque > 0 {
                        arrowPath.move(to: CGPoint(x: center.x + indicatorWidth / 2, y: indicatorY))
                        arrowPath.addLine(
                            to: CGPoint(x: center.x + indicatorWidth / 2 + 10, y: indicatorY))
                    } else {
                        arrowPath.move(to: CGPoint(x: center.x - indicatorWidth / 2, y: indicatorY))
                        arrowPath.addLine(
                            to: CGPoint(x: center.x - indicatorWidth / 2 - 10, y: indicatorY))
                    }
                    context.stroke(arrowPath, with: .color(indicatorColor), lineWidth: 3)
                }
            }
            .frame(width: viewSize, height: viewSize)
            .background(Color.white)
        }
    }

    #Preview {
        VStack {
            PendulumView(snapshot: PendulumSnapshot(theta: 0, thetaDot: 0, torque: 1.0))
            PendulumView(snapshot: PendulumSnapshot(theta: Float.pi / 4, thetaDot: 0, torque: -0.5))
            PendulumView(snapshot: PendulumSnapshot(theta: Float.pi, thetaDot: 0, torque: nil))
        }
    }
#endif
