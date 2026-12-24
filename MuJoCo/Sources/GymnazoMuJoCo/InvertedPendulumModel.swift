import Foundation
import Gymnazo

/// Rules of Gymnasium's `InvertedPendulum-v5` on top of a MuJoCo simulation.
struct InvertedPendulumModel: Sendable {
    static let maxAngle = 0.2
    static let maxForce: Float = 3
    static let observationCount = 4

    let frameSkip: Int
    let resetNoiseScale: Double

    private(set) var simulation: MuJoCoSimulation
    private var generator: SeededGenerator?
    private var needsReset = true

    init(frameSkip: Int, resetNoiseScale: Double) throws {
        guard frameSkip > 0 else {
            throw GymnazoError.invalidFrameSkip(frameSkip)
        }
        guard resetNoiseScale.isFinite, resetNoiseScale >= 0 else {
            throw GymnazoError.invalidConfiguration(
                "InvertedPendulum reset_noise_scale must be finite and non-negative.")
        }
        guard let xml = Bundle.module.url(forResource: "inverted_pendulum", withExtension: "xml")
        else {
            throw GymnazoError.operationFailed("inverted_pendulum.xml is missing from the package.")
        }
        self.frameSkip = frameSkip
        self.resetNoiseScale = resetNoiseScale
        self.simulation = try MuJoCoSimulation(xml: xml)
    }

    /// Cart position, pole angle, cart velocity and pole angular velocity.
    var state: [Double] {
        simulation.positions + simulation.velocities
    }

    mutating func reset(seed: UInt64?) -> [Float] {
        var generator =
            seed.map(SeededGenerator.init(seed:)) ?? self.generator
            ?? SeededGenerator(seed: UInt64.random(in: 0...UInt64.max))
        func noise() -> Double {
            Double.random(in: -resetNoiseScale...resetNoiseScale, using: &generator)
        }
        let positions = [noise(), noise()]
        let velocities = [noise(), noise()]
        self.generator = generator
        return reset(positions: positions, velocities: velocities)
    }

    mutating func reset(positions: [Double], velocities: [Double]) -> [Float] {
        simulation.reset(positions: positions, velocities: velocities)
        needsReset = false
        return state.map(Float.init)
    }

    mutating func step(
        action: [Float]
    ) throws -> (observation: [Float], reward: Double, terminated: Bool) {
        guard !needsReset else {
            throw GymnazoError.stepBeforeReset
        }
        guard action.count == 1, action[0].isFinite else {
            throw GymnazoError.invalidAction("InvertedPendulum needs one finite force.")
        }
        simulation.step(control: [Double(action[0])], count: frameSkip)
        let state = state
        let terminated = !state.allSatisfy(\.isFinite) || abs(state[1]) > Self.maxAngle
        return (state.map(Float.init), terminated ? 0 : 1, terminated)
    }
}
