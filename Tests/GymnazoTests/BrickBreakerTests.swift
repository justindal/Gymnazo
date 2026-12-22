import MLX
import Testing

@testable import Gymnazo

@Suite("Brick Breaker environment")
struct BrickBreakerTests {
    @Test
    func registersLegacyAndTypedEnvironments() async throws {
        let legacy = try await Gymnazo.make("BrickBreaker")
        let typed = try await Gymnazo.makeValue("BrickBreaker")

        #expect(legacy.spec?.id == "BrickBreaker")
        #expect(legacy.spec?.maxEpisodeSteps == 2_000)
        #expect(legacy.observationSpace.shape == [45])
        #expect(typed.id == "BrickBreaker")
        #expect(typed.observationSpace.flatDimension == 45)
        #expect(typed.actionSpace.flatDimension == 3)

        await #expect(throws: GymnazoError.self) {
            _ = try await Gymnazo.make("BrickBreaker", options: ["lives": 3])
        }
    }

    @Test
    func serveIsSeededAndHeadsDown() throws {
        var first = BrickBreakerModel()
        var second = BrickBreakerModel()
        var other = BrickBreakerModel()
        let observation = first.reset(seed: 42)

        #expect(observation == second.reset(seed: 42))
        #expect(observation != other.reset(seed: 43))
        #expect(first.velocityY > 0)
        #expect(observation.suffix(40).allSatisfy { $0 == 1 })
        // Without a seed the next serve continues the seeded stream.
        #expect(first.reset(seed: nil) == second.reset(seed: nil))
        #expect(first.snapshot.ballX != Double(observation[0]))
    }

    @Test
    func paddleMovesAndStopsAtTheWalls() throws {
        var model = BrickBreakerModel()
        _ = model.reset(seed: 1)
        _ = try model.step(action: 1)
        #expect(model.paddleX == 0.5)
        _ = try model.step(action: 2)
        #expect(abs(model.paddleX - 0.54) < 1e-9)

        model.place(ballX: 0.5, ballY: 0.6, velocityX: 0, velocityY: -0.001, paddleX: 0.12)
        _ = try model.step(action: 0)
        #expect(abs(model.paddleX - 0.1) < 1e-9)
        _ = try model.step(action: 0)
        #expect(abs(model.paddleX - 0.1) < 1e-9)
    }

    @Test
    func hittingABrickScoresAndTurnsTheBallAround() throws {
        var model = BrickBreakerModel()
        _ = model.reset(seed: 1)
        model.place(ballX: 0.3, ballY: 0.36, velocityX: 0, velocityY: -0.03, paddleX: 0.5)

        let result = try model.step(action: 1)
        #expect(result.reward == 1)
        #expect(result.score == 1)
        #expect(!result.terminated)
        #expect(model.velocityY == 0.03)
        // Column 2 of the bottom row.
        #expect(model.bricks.firstIndex(of: false) == 4 * 8 + 2)
        #expect(result.observation[5 + 4 * 8 + 2] == 0)
    }

    @Test
    func contactPointSetsTheBounceAngle() throws {
        var model = BrickBreakerModel()
        _ = model.reset(seed: 1)

        model.place(ballX: 0.5, ballY: 0.94, velocityX: 0, velocityY: 0.03, paddleX: 0.5)
        _ = try model.step(action: 1)
        #expect(model.velocityX == 0)
        #expect(model.velocityY == -0.03)

        model.place(ballX: 0.6, ballY: 0.94, velocityX: 0, velocityY: 0.03, paddleX: 0.5)
        _ = try model.step(action: 1)
        #expect(model.velocityX > 0.025)
        #expect(model.velocityY < 0)
    }

    @Test
    func missingTheBallEndsTheEpisode() throws {
        var model = BrickBreakerModel()
        _ = model.reset(seed: 1)
        model.place(ballX: 0.9, ballY: 0.99, velocityX: 0, velocityY: 0.03, paddleX: 0.1)

        let result = try model.step(action: 1)
        #expect(result.reward == -1)
        #expect(result.terminated)
        #expect(!result.won)
        #expect(result.observation[1] == 1)
        #expect(throws: GymnazoError.self) { _ = try model.step(action: 1) }
    }

    @Test
    func observationsStayInsideTheSpace() throws {
        var environment = try BrickBreakerValueEnvironment()
        var generator = SeededGenerator(seed: 5)
        var observation = try environment.resetValue(seed: 5).observation
        for _ in 0..<2_000 {
            #expect(environment.valueObservationSpace.containsValue(observation))
            let step = try environment.stepValue(Int.random(in: 0..<3, using: &generator))
            observation =
                step.terminated ? try environment.resetValue().observation : step.observation
        }
    }

    @Test
    func followingTheBallBeatsRandomPlay() throws {
        func meanScore(_ policy: (BrickBreakerModel, inout SeededGenerator) -> Int) throws -> Double {
            var generator = SeededGenerator(seed: 9)
            var total = 0
            for episode in 0..<10 {
                var model = BrickBreakerModel()
                _ = model.reset(seed: UInt64(episode))
                for _ in 0..<2_000 {
                    if try model.step(action: policy(model, &generator)).terminated { break }
                }
                total += model.score
            }
            return Double(total) / 10
        }

        let random = try meanScore { _, generator in Int.random(in: 0..<3, using: &generator) }
        let tracking = try meanScore { model, _ in
            let gap = model.ballX - model.paddleX
            return abs(gap) <= 0.03 ? 1 : (gap > 0 ? 2 : 0)
        }
        #expect(random < 5)
        #expect(tracking > 30)
    }

    @Test
    func typedEnvironmentMatchesLegacyTrace() throws {
        var legacy = BrickBreaker()
        var typed = try BrickBreakerValueEnvironment()
        let legacyReset = try legacy.reset(seed: 17)
        let typedReset = try typed.resetValue(seed: 17)
        #expect(legacyReset.obs.asArray(Float.self) == typedReset.observation.elements)

        for action in [0, 1, 2, 2, 0, 1, 2, 0] {
            let legacyStep = try legacy.step(MLXArray(Int32(action)))
            let typedStep = try typed.stepValue(action)
            #expect(legacyStep.obs.asArray(Float.self) == typedStep.observation.elements)
            #expect(legacyStep.reward == typedStep.reward)
            #expect(legacyStep.terminated == typedStep.terminated)
        }
    }

    @Test
    func rejectsInvalidActionsAndStepsBeforeReset() throws {
        var environment = BrickBreaker()
        #expect(throws: GymnazoError.self) {
            _ = try environment.step(MLXArray(Int32(1)))
        }
        _ = try environment.reset(seed: 3)
        #expect(throws: GymnazoError.self) {
            _ = try environment.step(MLXArray(Int32(3)))
        }
    }

    @Test
    func passesTheEnvironmentChecker() async throws {
        let environment = try await Gymnazo.make("BrickBreaker")
        try Gymnazo.checkEnv(environment.unwrapped)
    }

    @Test
    func humanRenderReturnsSnapshot() throws {
        var environment = BrickBreaker(renderMode: .human)
        _ = try environment.reset(seed: 5)
        guard case .other(let value) = try environment.render() else {
            Issue.record("Expected a snapshot render output")
            return
        }
        #expect(value is BrickBreakerSnapshot)
    }
}
