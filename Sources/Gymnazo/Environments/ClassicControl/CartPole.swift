import Foundation
import MLX
import SpriteKit
#if canImport(_SpriteKit_SwiftUI)
    import _SpriteKit_SwiftUI
#endif

#if canImport(SwiftUI)
    import SwiftUI
#endif

/// Classic cart-pole system implemented by Rich Sutton et al.
///
/// This environment corresponds to the version of the cart-pole problem described by Barto, Sutton, and Anderson in
/// ["Neuronlike Adaptive Elements That Can Solve Difficult Learning Control Problem"](https://ieeexplore.ieee.org/document/6313077).
/// A pole is attached by an un-actuated joint to a cart, which moves along a frictionless track.
/// The pendulum is placed upright on the cart and the goal is to balance the pole by applying forces
/// in the left and right direction on the cart.
///
/// ## Description
///
/// The goal is to balance the pole by applying forces in the left and right direction on the cart.
/// The velocity that is reduced or increased by the applied force is not fixed and depends on the angle
/// the pole is pointing. The center of gravity of the pole varies the amount of energy needed to move the cart underneath it.
///
/// ## Action Space
///
/// The action is an `Int` with values `{0, 1}` indicating the direction of the fixed force the cart is pushed with:
///
/// | Action | Direction            |
/// |--------|----------------------|
/// | 0      | Push cart to the left  |
/// | 1      | Push cart to the right |
///
/// ## Observation Space
///
/// The observation is an `MLXArray` with shape `(4,)` containing:
///
/// | Index | Observation           | Min                 | Max               |
/// |-------|-----------------------|---------------------|-------------------|
/// | 0     | Cart Position         | -4.8                | 4.8               |
/// | 1     | Cart Velocity         | -Inf                | Inf               |
/// | 2     | Pole Angle (radians)  | ~-0.418 rad (-24°)  | ~0.418 rad (24°)  |
/// | 3     | Pole Angular Velocity | -Inf                | Inf               |
///
/// > Note: While the ranges above denote the possible values for the observation space,
/// > the episode terminates if the cart leaves `(-2.4, 2.4)` or the pole angle exceeds `±12°`.
///
/// ## Rewards
///
/// A reward of **+1** is given for every step taken, including the termination step.
/// The reward threshold is 500 for v1.
///
/// ## Starting State
///
/// All observations are assigned a uniformly random value in `(-0.05, 0.05)`.
///
/// ## Episode End
///
/// The episode ends if any one of the following occurs:
///
/// **Termination:**
/// 1. Pole Angle is greater than ±12°
/// 2. Cart Position is greater than ±2.4 (center of the cart reaches the edge of the display)
///
/// **Truncation:**
/// - Episode length is greater than 500 (when wrapped with ``TimeLimit``)
///
/// ## Arguments
///
/// - `render_mode`: The render mode (`"human"` or `"rgb_array"`).
///
/// ## Version History
///
/// - v1: Initial Swift port. `max_time_steps` is 500.
///
/// ## References
///
/// - [Cart-pole equations](https://coneural.org/florian/papers/05_cart_pole.pdf)
/// - [Original implementation](https://perma.cc/C9ZM-652R)
public struct CartPole: Env {
    /// The gravitational acceleration.
    public let gravity: Float = 9.8
    /// The mass of the cart.
    public let masscart: Float = 1.0
    /// The mass of the pole.
    public let masspole: Float = 0.1
    /// The combined mass of the cart and pole.
    public let total_mass: Float
    /// Half the length of the pole.
    public let length: Float = 0.5
    /// The pole mass times half its length.
    public let polemass_length: Float
    /// The force applied by an action.
    public let force_mag: Float = 10.0
    /// The simulation time step in seconds.
    public let tau: Float = 0.02
    /// The integrator: `"euler"` or `"semi-implicit euler"`.
    public let kinematics_integrator: String = "euler"

    /// The pole angle at which the episode terminates.
    public let theta_threshold_radians: Float = 12 * 2 * Float.pi / 360
    /// The cart position at which the episode terminates.
    public let x_threshold: Float = 2.4

    /// The current physical state, or `nil` before the first reset.
    public var state: [Float]? = nil
    /// Steps taken since the episode terminated, used to warn about stepping a finished episode.
    public var steps_beyond_terminated: Int? = nil

    public let actionSpace: any Space
    public let observationSpace: any Space

    public var spec: EnvSpec? = nil
    public var renderMode: RenderMode? = nil

    /// Uses Sutton and Barto's reward: `0` per step and `-1` on termination.
    public let suttonBartoReward: Bool

    private var randomGenerator: SeededGenerator?

    /// Creates a CartPole environment.
    ///
    /// - Parameters:
    ///   - renderMode: The render mode.
    ///   - suttonBartoReward: When `true`, rewards are `0` per step and `-1` on (and after)
    ///     termination, as in Gymnasium's `sutton_barto_reward`. Default `false` gives `+1` per step.
    public init(renderMode: RenderMode? = nil, suttonBartoReward: Bool = false) {
        self.renderMode = renderMode
        self.suttonBartoReward = suttonBartoReward

        self.total_mass = masscart + masspole
        self.polemass_length = masspole * length

        self.actionSpace = Discrete(n: 2)

        let high: [Float] = [
            x_threshold * 2,
            Float.greatestFiniteMagnitude,
            theta_threshold_radians * 2,
            Float.greatestFiniteMagnitude,
        ]

        self.observationSpace = Box(
            low: -MLXArray(high),
            high: MLXArray(high),
            dtype: .float32
        )
    }

    private func toInt(_ action: MLXArray) -> Int {
        Int(action.singletonValue(Int32.self))
    }

    /// Takes a step in the environment using the given action.
    ///
    /// Applies the action force to the cart and simulates one timestep of physics.
    ///
    /// - Parameter action: The action to take: `0` (push left) or `1` (push right).
    /// - Returns: A tuple containing:
    ///   - `obs`: The new observation `[x, x_dot, theta, theta_dot]`
    ///   - `reward`: `+1.0` for each step (including termination)
    ///   - `terminated`: `true` if cart or pole exceeded thresholds
    ///   - `truncated`: Always `false` (truncation handled by wrappers)
    ///   - `info`: Empty dictionary
    public mutating func step(_ action: MLXArray) throws -> Step {
        let a = toInt(action)
        guard let currentState = state else {
            throw GymnazoError.stepBeforeReset
        }

        guard a == 0 || a == 1 else {
            throw GymnazoError.invalidAction("Invalid action: \(a). Must be 0 or 1.")
        }

        let x = currentState[0]
        let xDot = currentState[1]
        let theta = currentState[2]
        let thetaDot = currentState[3]

        let force = a == 1 ? force_mag : -force_mag
        let costheta = cos(theta)
        let sintheta = sin(theta)

        let temp = (force + polemass_length * thetaDot * thetaDot * sintheta) / total_mass
        let thetaacc =
            (gravity * sintheta - costheta * temp)
            / (length * (4.0 / 3.0 - masspole * costheta * costheta / total_mass))
        let xacc = temp - polemass_length * thetaacc * costheta / total_mass

        var newX = x
        var newXDot = xDot
        var newTheta = theta
        var newThetaDot = thetaDot

        if kinematics_integrator == "euler" {
            newX = x + tau * xDot
            newXDot = xDot + tau * xacc
            newTheta = theta + tau * thetaDot
            newThetaDot = thetaDot + tau * thetaacc
        } else {
            newXDot = xDot + tau * xacc
            newX = x + tau * newXDot
            newThetaDot = thetaDot + tau * thetaacc
            newTheta = theta + tau * newThetaDot
        }

        self.state = [newX, newXDot, newTheta, newThetaDot]

        let terminated = Bool(
            newX < -x_threshold || newX > x_threshold || newTheta < -theta_threshold_radians
                || newTheta > theta_threshold_radians
        )

        var reward: Double = 0.0
        if !terminated {
            reward = suttonBartoReward ? 0.0 : 1.0
        } else if steps_beyond_terminated == nil {
            steps_beyond_terminated = 0
            reward = suttonBartoReward ? -1.0 : 1.0
        } else {
            if steps_beyond_terminated == 0 {
                print(
                    "You are calling 'step()' even though this environment has already returned terminated = True. You should always call 'reset()' once you receive 'terminated = True' -- any further steps are undefined behavior."
                )
            }
            steps_beyond_terminated! += 1
            reward = suttonBartoReward ? -1.0 : 0.0
        }

        return Step(
            obs: MLXArray(self.state!),
            reward: reward,
            terminated: terminated,
            truncated: false,
            info: [:]
        )
    }

    /// Resets the environment to an initial state.
    ///
    /// Initializes all state values to a random value in `(-0.05, 0.05)`.
    ///
    /// - Parameters:
    ///   - seed: Optional random seed for reproducibility.
    ///   - options: Optional `low` and `high` bounds for the initial state,
    ///     defaulting to `-0.05` and `0.05` as in Gymnasium.
    /// - Returns: A tuple containing:
    ///   - `obs`: The initial observation `[x, x_dot, theta, theta_dot]`
    ///   - `info`: Empty dictionary
    public mutating func reset(seed: UInt64? = nil, options: EnvOptions? = nil) throws -> Reset {
        let bounds = try ResetOptionParser.bounds(options, low: -0.05, high: 0.05)
        if let seed {
            self.randomGenerator = SeededGenerator(seed: seed)
        } else if self.randomGenerator == nil {
            self.randomGenerator = SeededGenerator(seed: UInt64.random(in: 0...UInt64.max))
        }

        self.state = (0..<4).map { _ in randomGenerator!.uniform(in: bounds) }
        self.steps_beyond_terminated = nil

        return Reset(obs: MLXArray(self.state!), info: [:])
    }

    /// Renders the environment.
    ///
    /// - Returns: Depends on `render_mode`:
    ///   - `"human"`: Returns a `CartPoleSnapshot` for creating a `CartPoleView`
    ///   - `"rgb_array"`: Not yet implemented, returns `nil`
    ///   - `nil`: Returns `nil`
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
            return .frame(ClassicControlImageRenderer.image(cartPole: currentSnapshot, poleLength: length))
        case .ansi, .statePixels, .rgbArrayList, .depthArray, .depthArrayList:
            return nil
        }
    }

    /// The state needed to draw the current frame.
    public var currentSnapshot: CartPoleSnapshot {
        guard let s = state else { return CartPoleSnapshot.zero }
        let x = s[0]
        let theta = s[2]
        return CartPoleSnapshot(x: x, theta: theta, x_threshold: x_threshold)
    }
}

/// The state needed to draw a CartPole frame.
public struct CartPoleSnapshot: Sendable, Equatable {
    /// The cart position.
    public let x: Float
    /// The pole angle, in radians.
    public let theta: Float
    /// The cart position at which the episode terminates.
    public let x_threshold: Float

    /// A snapshot with the cart centered and the pole upright.
    public static let zero = CartPoleSnapshot(x: 0, theta: 0, x_threshold: 2.4)
}

#if canImport(SwiftUI) && canImport(SpriteKit)
    /// A SwiftUI view that draws a CartPole snapshot.
    public struct CartPoleView: View {
        let snapshot: CartPoleSnapshot
        @State private var scene = CartPoleScene()

        /// Creates a view of `snapshot`.
        public init(snapshot: CartPoleSnapshot) {
            self.snapshot = snapshot
        }

        public var body: some View {
            if #available(iOS 17.0, *) {
                SpriteView(scene: scene)
                    .frame(minWidth: 400, minHeight: 300)
                    .onChange(of: snapshot) {
                        scene.updateSnapshot(snapshot)
                    }
                    .onAppear {
                        scene.updateSnapshot(snapshot)
                    }
            } else {
            }
        }
    }

    class CartPoleScene: SKScene {
        var snapshot: CartPoleSnapshot = .zero

        private let cart = SKShapeNode(rectOf: CGSize(width: 50, height: 30))
        private let pole = SKShapeNode(rectOf: CGSize(width: 10, height: 100))
        private let axle = SKShapeNode(circleOfRadius: 5)
        private let track = SKShapeNode(rectOf: CGSize(width: 600, height: 2))

        override init(size: CGSize = CGSize(width: 600, height: 400)) {
            super.init(size: size)
            self.scaleMode = .aspectFit
            self.backgroundColor = .white
        }

        required init?(coder aDecoder: NSCoder) {
            return nil
        }

        func updateSnapshot(_ newSnapshot: CartPoleSnapshot) {
            self.snapshot = newSnapshot
            updatePositions()
        }

        override func didMove(to view: SKView) {
            setupScene()
            updatePositions()
        }

        private func setupScene() {
            track.fillColor = .black
            track.strokeColor = .black
            track.position = CGPoint(x: size.width / 2, y: 100)
            addChild(track)

            cart.fillColor = .black
            cart.strokeColor = .black
            addChild(cart)

            pole.fillColor = .brown
            pole.strokeColor = .brown
            let polePath = CGMutablePath()
            polePath.addRect(CGRect(x: -5, y: 0, width: 10, height: 100))
            pole.path = polePath
            addChild(pole)

            axle.fillColor = .cyan
            axle.strokeColor = .cyan
            addChild(axle)
        }

        private func updatePositions() {
            let worldWidth = Float(snapshot.x_threshold * 2)
            let scale = Float(size.width) / worldWidth

            let cartX = Float(size.width) / 2 + snapshot.x * scale
            let cartY: Float = 100

            cart.position = CGPoint(x: Double(cartX), y: Double(cartY))
            pole.position = CGPoint(x: Double(cartX), y: Double(cartY))
            axle.position = CGPoint(x: Double(cartX), y: Double(cartY))

            pole.zRotation = CGFloat(-snapshot.theta)
        }
    }
#endif
