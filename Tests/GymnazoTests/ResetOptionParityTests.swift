import MLX
import Testing

@testable import Gymnazo

@Suite("Gymnasium reset options for classic control")
struct ResetOptionParityTests {
    // MARK: - MLX path

    @Test
    func cartPoleReadsDoubleBounds() throws {
        var env = CartPole()
        let obs = try env.reset(seed: 0, options: ["low": 0.02, "high": 0.02]).obs
        expectClose(obs.asArray(Float.self), [0.02, 0.02, 0.02, 0.02])
    }

    @Test
    func cartPoleBoundsStayInRange() throws {
        var env = CartPole()
        for seed in UInt64(0)..<20 {
            let obs = try env.reset(seed: seed, options: ["low": -0.2, "high": 0.2]).obs
            #expect(obs.asArray(Float.self).allSatisfy { (-0.2...0.2).contains($0) })
        }
    }

    @Test
    func mountainCarReadsDoubleBounds() throws {
        var discrete = MountainCar()
        let obs = try discrete.reset(seed: 0, options: ["low": -0.5, "high": -0.5]).obs
        expectClose(obs.asArray(Float.self), [-0.5, 0])

        var continuous = MountainCarContinuous()
        let continuousObs = try continuous.reset(seed: 0, options: ["low": -0.5, "high": -0.5]).obs
        expectClose(continuousObs.asArray(Float.self), [-0.5, 0])
    }

    @Test
    func acrobotReadsDoubleAndIntBounds() throws {
        var env = Acrobot()
        let fromDouble = try env.reset(seed: 0, options: ["low": 0.0, "high": 0.0]).obs
        expectClose(fromDouble.asArray(Float.self), [1, 0, 1, 0, 0, 0])
        let fromInt = try env.reset(seed: 0, options: ["low": 0, "high": 0]).obs
        expectClose(fromInt.asArray(Float.self), [1, 0, 1, 0, 0, 0])
    }

    @Test
    func pendulumReadsDoubleInitWidths() throws {
        var env = Pendulum()
        let obs = try env.reset(seed: 0, options: ["x_init": 0.0, "y_init": 0.0]).obs
        expectClose(obs.asArray(Float.self), [1, 0, 0])
    }

    @Test
    func defaultsMatchGymnasiumWithoutOptions() throws {
        var cartPole = CartPole()
        var withEmpty = CartPole()
        let plain = try cartPole.reset(seed: 3).obs.asArray(Float.self)
        let empty = try withEmpty.reset(seed: 3, options: [:]).obs.asArray(Float.self)
        expectClose(plain, empty)
        #expect(plain.allSatisfy { (-0.05...0.05).contains($0) })

        var mountainCar = MountainCar()
        let position = try mountainCar.reset(seed: 3).obs.asArray(Float.self)[0]
        #expect((-0.6 ... -0.4).contains(position))
    }

    @Test
    func invalidBoundsThrow() {
        var cartPole = CartPole()
        #expect(throws: GymnazoError.self) {
            _ = try cartPole.reset(seed: 0, options: ["low": 0.1, "high": -0.1])
        }
        var mountainCar = MountainCar()
        #expect(throws: GymnazoError.self) {
            _ = try mountainCar.reset(seed: 0, options: ["low": "far"])
        }
        var continuous = MountainCarContinuous()
        #expect(throws: GymnazoError.self) {
            _ = try continuous.reset(seed: 0, options: ["high": Double.nan])
        }
        var acrobot = Acrobot()
        #expect(throws: GymnazoError.self) {
            _ = try acrobot.reset(seed: 0, options: ["low": 1.0, "high": 0.0])
        }
        var pendulum = Pendulum()
        #expect(throws: GymnazoError.self) {
            _ = try pendulum.reset(seed: 0, options: ["x_init": -1.0])
        }
    }

    // MARK: - Typed path

    @Test
    func typedEnvironmentsReadBounds() throws {
        var cartPole = try CartPoleValueEnvironment()
        let cartPoleObs = try cartPole.resetValue(
            seed: 0, options: ["low": .double(0.02), "high": .double(0.02)]
        ).observation
        expectClose(cartPoleObs.elements, [0.02, 0.02, 0.02, 0.02])

        var mountainCar = try MountainCarValueEnvironment()
        let mountainCarObs = try mountainCar.resetValue(
            seed: 0, options: ["low": .double(-0.5), "high": .double(-0.5)]
        ).observation
        expectClose(mountainCarObs.elements, [-0.5, 0])

        var continuous = try MountainCarContinuousValueEnvironment()
        let continuousObs = try continuous.resetValue(
            seed: 0, options: ["low": .discrete(-1), "high": .discrete(-1)]
        ).observation
        expectClose(continuousObs.elements, [-1, 0])
    }

    @Test
    func typedEnvironmentsMatchMLXUnderBounds() throws {
        var legacy = CartPole()
        var typed = try CartPoleValueEnvironment()
        let legacyObs = try legacy.reset(seed: 11, options: ["low": -0.1, "high": 0.1]).obs
        let typedObs = try typed.resetValue(
            seed: 11, options: ["low": .double(-0.1), "high": .double(0.1)]
        ).observation
        expectClose(legacyObs.asArray(Float.self), typedObs.elements)
    }

    @Test
    func typedEnvironmentsRejectUnknownAndInvalidOptions() throws {
        var cartPole = try CartPoleValueEnvironment()
        #expect(throws: GymnazoError.self) {
            _ = try cartPole.resetValue(seed: 0, options: ["x_init": .double(0)])
        }
        var mountainCar = try MountainCarValueEnvironment()
        #expect(throws: GymnazoError.self) {
            _ = try mountainCar.resetValue(
                seed: 0, options: ["low": .double(-0.4), "high": .double(-0.6)]
            )
        }
        var continuous = try MountainCarContinuousValueEnvironment()
        #expect(throws: GymnazoError.self) {
            _ = try continuous.resetValue(seed: 0, options: ["low": .text("far")])
        }
    }

    private func expectClose(_ lhs: [Float], _ rhs: [Float]) {
        #expect(lhs.count == rhs.count)
        for (left, right) in zip(lhs, rhs) {
            #expect(abs(left - right) < 0.000_01)
        }
    }
}
