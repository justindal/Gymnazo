import Foundation
import MLX
import Testing

@testable import Gymnazo

@Suite("Drone environment")
struct DroneTests {
    static func model(wind: Bool = false, movingTarget: Bool = false) throws -> DroneModel {
        try DroneModel(enableWind: wind, windPower: 1, movingTarget: movingTarget)
    }

    /// A hand-tuned controller that flies to the target.
    static func pilot(_ model: DroneModel) -> [Float] {
        let accelerationX = min(
            max(2 * (model.targetX - model.x) - 2.5 * model.velocityX, -4), 4)
        let accelerationY = 4 * (model.targetY - model.y) - 4 * model.velocityY
        let force = DroneModel.gravity * DroneModel.thrustRange
        let lift = accelerationY / force
        let tilt = -accelerationX / DroneModel.gravity
        let turn =
            (20 * (tilt - model.angle) - 8 * model.angularVelocity)
            * DroneModel.inertia / DroneModel.armLength / force
        return [Float(lift - turn), Float(lift + turn)]
    }

    static func meanReturn(
        of model: DroneModel,
        policy: (DroneModel, inout SeededGenerator) -> [Float]
    ) throws -> Double {
        var generator = SeededGenerator(seed: 4)
        var total = 0.0
        for episode in 0..<20 {
            var model = model
            _ = model.reset(seed: UInt64(episode))
            for _ in 0..<250 {
                let result = try model.step(action: policy(model, &generator))
                total += result.reward
                if result.terminated { break }
            }
        }
        return total / 20
    }

    @Test
    func registersLegacyAndTypedEnvironments() async throws {
        let legacy = try await Gymnazo.make("Drone")
        let typed = try await Gymnazo.makeValue("Drone")

        #expect(legacy.spec?.id == "Drone")
        #expect(legacy.spec?.maxEpisodeSteps == 250)
        #expect(legacy.observationSpace.shape == [9])
        #expect(legacy.actionSpace.shape == [2])
        #expect(typed.id == "Drone")
        #expect(typed.observationSpace.flatDimension == 9)
        #expect(typed.actionSpace.flatDimension == 2)
    }

    @Test
    func readsCreationOptions() async throws {
        let options: EnvOptions = ["enable_wind": true, "wind_power": 3, "moving_target": true]
        _ = try await Gymnazo.make("Drone", options: options)
        _ = try await Gymnazo.makeValue("Drone", options: options)

        await #expect(throws: GymnazoError.self) {
            _ = try await Gymnazo.make("Drone", options: ["wind_power": -1])
        }
        await #expect(throws: GymnazoError.self) {
            _ = try await Gymnazo.makeValue("Drone", options: ["gravity": 5])
        }
    }

    @Test
    func resetIsSeeded() throws {
        var first = try Self.model()
        var second = try Self.model()
        let observation = first.reset(seed: 42)
        #expect(observation == second.reset(seed: 42))
        #expect(observation != second.reset(seed: 43))
        #expect(abs(first.x) <= 1)
        #expect(abs(first.targetX) <= 1.2)
    }

    @Test
    func zeroCommandsBalanceGravity() throws {
        var model = try Self.model()
        _ = model.reset(seed: 1)
        let start = model.y
        for _ in 0..<10 {
            _ = try model.step(action: [0, 0])
        }
        // The small starting tilt costs almost no lift.
        #expect(abs(model.y - start) < 0.02)
        #expect(abs(model.angularVelocity) < 1e-9)
    }

    @Test
    func rotorsClimbAndTurn() throws {
        var climbing = try Self.model()
        _ = climbing.reset(seed: 1)
        _ = try climbing.step(action: [1, 1])
        #expect(climbing.velocityY > 0)
        #expect(climbing.angularVelocity == 0)

        var turning = try Self.model()
        _ = turning.reset(seed: 1)
        _ = try turning.step(action: [-1, 1])
        #expect(turning.angularVelocity > 0)
    }

    @Test
    func commandsAreClipped() throws {
        var full = try Self.model()
        var beyond = try Self.model()
        _ = full.reset(seed: 1)
        _ = beyond.reset(seed: 1)
        let expected = try full.step(action: [1, -1])
        let clipped = try beyond.step(action: [5, -5])
        #expect(expected.observation == clipped.observation)
        #expect(expected.reward == clipped.reward)
    }

    @Test
    func crashingEndsTheEpisode() throws {
        var model = try Self.model()
        _ = model.reset(seed: 1)
        var last: DroneModel.Result?
        for _ in 0..<250 {
            last = try model.step(action: [-1, 1])
            if last?.terminated == true { break }
        }
        #expect(last?.terminated == true)
        #expect(last?.reward == -10)
        #expect(throws: GymnazoError.self) { _ = try model.step(action: [0, 0]) }
    }

    @Test
    func optionsMoveTheTargetAndPushTheDrone() throws {
        var moving = try Self.model(movingTarget: true)
        _ = moving.reset(seed: 1)
        let target = moving.targetX
        _ = try moving.step(action: [0, 0])
        #expect(moving.targetX != target)

        var calm = try Self.model()
        var windy = try Self.model(wind: true)
        _ = calm.reset(seed: 1)
        _ = windy.reset(seed: 1)
        #expect(calm.x == windy.x)
        _ = try calm.step(action: [0, 0])
        _ = try windy.step(action: [0, 0])
        #expect(calm.x != windy.x)
        #expect(calm.targetX == windy.targetX)
    }

    @Test
    func aSimplePilotHoldsTheTarget() throws {
        let still = try Self.model()
        let random = try Self.meanReturn(of: still) { _, generator in
            [generator.uniform(in: -1...1), generator.uniform(in: -1...1)]
        }
        let piloted = try Self.meanReturn(of: still) { model, _ in Self.pilot(model) }
        #expect(random < 50)
        #expect(piloted > 210)

        let hard = try Self.model(wind: true, movingTarget: true)
        let pilotedInWind = try Self.meanReturn(of: hard) { model, _ in Self.pilot(model) }
        #expect(pilotedInWind > 120)
    }

    @Test
    func observationsStayInsideTheSpace() throws {
        var environment = try DroneValueEnvironment(enableWind: true, movingTarget: true)
        var generator = SeededGenerator(seed: 5)
        var observation = try environment.resetValue(seed: 5).observation
        for _ in 0..<2_000 {
            #expect(environment.valueObservationSpace.containsValue(observation))
            let action = try TensorValue(
                [generator.uniform(in: -1...1), generator.uniform(in: -1...1)], shape: [2])
            let step = try environment.stepValue(action)
            observation =
                step.terminated ? try environment.resetValue().observation : step.observation
        }
    }

    @Test
    func typedEnvironmentMatchesLegacyTrace() throws {
        var legacy = try Drone()
        var typed = try DroneValueEnvironment()
        let legacyReset = try legacy.reset(seed: 17)
        let typedReset = try typed.resetValue(seed: 17)
        #expect(legacyReset.obs.asArray(Float.self) == typedReset.observation.elements)

        for action in [[0, 0], [1, 1], [-0.5, 0.5], [0.5, -0.5]] as [[Float]] {
            let legacyStep = try legacy.step(MLXArray(action))
            let typedStep = try typed.stepValue(TensorValue(action, shape: [2]))
            #expect(legacyStep.obs.asArray(Float.self) == typedStep.observation.elements)
            #expect(legacyStep.reward == typedStep.reward)
            #expect(legacyStep.terminated == typedStep.terminated)
        }
    }

    @Test
    func rejectsInvalidActionsAndStepsBeforeReset() throws {
        var environment = try Drone()
        #expect(throws: GymnazoError.self) {
            _ = try environment.step(MLXArray([0, 0] as [Float]))
        }
        _ = try environment.reset(seed: 3)
        #expect(throws: GymnazoError.self) {
            _ = try environment.step(MLXArray([0] as [Float]))
        }
        #expect(throws: GymnazoError.self) {
            _ = try environment.step(MLXArray([0, Float.nan]))
        }
    }

    @Test
    func passesTheEnvironmentChecker() async throws {
        let environment = try await Gymnazo.make("Drone")
        try Gymnazo.checkEnv(environment.unwrapped)
    }

    @Test
    func humanRenderReturnsSnapshot() throws {
        var environment = try Drone(renderMode: .human)
        _ = try environment.reset(seed: 5)
        guard case .other(let value) = try environment.render() else {
            Issue.record("Expected a snapshot render output")
            return
        }
        #expect(value is DroneSnapshot)
    }
}
