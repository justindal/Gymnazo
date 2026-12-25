import MLX
import Testing

@testable import Gymnazo

@Suite("Key and Door environment", .serialized)
struct KeyDoorTests {
    /// The shortest route through the 8-by-8 room: key, door, goal.
    static let shortestRoute =
        [Int](repeating: 2, count: 7)
        + [Int](repeating: 0, count: 3) + [Int](repeating: 1, count: 4)
        + [Int](repeating: 1, count: 3) + [Int](repeating: 2, count: 3)

    @Test
    func registersLegacyAndTypedEnvironments() async throws {
        let legacy = try await Gymnazo.make("KeyDoor")
        let typed = try await Gymnazo.makeValue("KeyDoor")

        #expect(legacy.spec?.id == "KeyDoor")
        #expect(legacy.spec?.maxEpisodeSteps == 200)
        #expect((legacy.observationSpace as? Discrete)?.n == 128)
        #expect(typed.id == "KeyDoor")
        #expect(typed.observationSpace.flatDimension == 128)
        #expect(typed.actionSpace.flatDimension == 4)
    }

    @Test
    func readsCreationOptions() async throws {
        let small = try await Gymnazo.make("KeyDoor", options: ["size": 6])
        #expect((small.observationSpace as? Discrete)?.n == 72)
        let typed = try await Gymnazo.makeValue("KeyDoor", options: ["size": 6, "key_reward": 0.5])
        #expect(typed.observationSpace.flatDimension == 72)

        await #expect(throws: GymnazoError.self) {
            _ = try await Gymnazo.make("KeyDoor", options: ["size": 7])
        }
        await #expect(throws: GymnazoError.self) {
            _ = try await Gymnazo.makeValue("KeyDoor", options: ["size": "8"])
        }
        await #expect(throws: GymnazoError.self) {
            _ = try await Gymnazo.make("KeyDoor", options: ["rooms": 3])
        }
    }

    @Test
    func shortestRouteReachesTheGoal() throws {
        var environment = try KeyDoorValueEnvironment()
        #expect(try environment.resetValue(seed: 1).observation == 0)

        var last: ValueStep<Int>?
        for (index, action) in Self.shortestRoute.enumerated() {
            let step = try environment.stepValue(action)
            #expect(step.terminated == (index == 19))
            #expect(step.reward == (index == 19 ? 1 : -0.01))
            last = step
        }
        #expect(last?.observation == 127)
        #expect(last?.info == ["has_key": .bool(true)])
    }

    @Test
    func lockedDoorBlocksUntilTheKeyIsHeld() throws {
        var environment = try KeyDoorValueEnvironment()
        _ = try environment.resetValue(seed: 1)
        for action in [2, 2, 2, 2, 1, 1, 1] {
            _ = try environment.stepValue(action)
        }
        // Row 4, column 3: the door is one cell to the right.
        let blocked = try environment.stepValue(1)
        #expect(blocked.observation == 4 * 8 + 3)
        #expect(blocked.info == ["has_key": .bool(false)])
    }

    @Test
    func wallsAndEdgesKeepTheAgentInPlace() throws {
        var environment = try KeyDoorValueEnvironment()
        _ = try environment.resetValue(seed: 1)
        #expect(try environment.stepValue(0).observation == 0)
        #expect(try environment.stepValue(3).observation == 0)
        for _ in 0..<3 {
            _ = try environment.stepValue(1)
        }
        #expect(try environment.stepValue(1).observation == 3)
    }

    @Test
    func keyRewardIsPaidOnce() throws {
        var environment = try KeyDoorValueEnvironment(keyReward: 0.5)
        _ = try environment.resetValue(seed: 1)
        for _ in 0..<6 {
            #expect(try environment.stepValue(2).reward == -0.01)
        }
        #expect(try environment.stepValue(2).reward == 0.49)
        _ = try environment.stepValue(0)
        #expect(try environment.stepValue(2).reward == -0.01)
    }

    @Test
    func resetPutsTheKeyBack() throws {
        var environment = try KeyDoor()
        _ = try environment.reset(seed: 1)
        for _ in 0..<7 {
            _ = try environment.step(MLXArray(Int32(2)))
        }
        #expect(environment.currentSnapshot.hasKey)
        let reset = try environment.reset()
        #expect(reset.obs.item(Int32.self) == 0)
        #expect(!environment.currentSnapshot.hasKey)
    }

    @Test
    func rejectsInvalidActionsAndStepsOutsideAnEpisode() throws {
        var environment = try KeyDoor()
        #expect(throws: GymnazoError.self) {
            _ = try environment.step(MLXArray(Int32(0)))
        }
        _ = try environment.reset(seed: 1)
        #expect(throws: GymnazoError.self) {
            _ = try environment.step(MLXArray(Int32(4)))
        }

        var typed = try KeyDoorValueEnvironment()
        _ = try typed.resetValue(seed: 1)
        for action in Self.shortestRoute {
            _ = try typed.stepValue(action)
        }
        #expect(throws: GymnazoError.self) { _ = try typed.stepValue(0) }
    }

    @Test
    func typedEnvironmentMatchesLegacyTrace() throws {
        var legacy = try KeyDoor()
        var typed = try KeyDoorValueEnvironment()
        let start = try legacy.reset(seed: 3).obs.item(Int32.self)
        #expect(try typed.resetValue(seed: 3).observation == Int(start))

        for action in Self.shortestRoute {
            let legacyStep = try legacy.step(MLXArray(Int32(action)))
            let typedStep = try typed.stepValue(action)
            #expect(Int(legacyStep.obs.item(Int32.self)) == typedStep.observation)
            #expect(legacyStep.reward == typedStep.reward)
            #expect(legacyStep.terminated == typedStep.terminated)
        }
    }

    @Test
    func passesTheEnvironmentChecker() async throws {
        let environment = try await Gymnazo.make("KeyDoor", options: ["render_mode": "ansi"])
        try Gymnazo.checkEnv(environment.unwrapped)
    }

    @Test
    func ansiRenderShowsTheRoom() throws {
        var environment = try KeyDoor(renderMode: .ansi, size: 6)
        _ = try environment.reset(seed: 1)
        guard case .ansi(let text) = try environment.render() else {
            Issue.record("Expected an ANSI frame")
            return
        }
        #expect(
            text == """
                @ . . # . .
                . . . # . .
                . . . # . .
                . . . D . .
                . . . # . .
                K . . # . G
                """
        )
    }

    @Test
    func humanRenderReturnsSnapshot() throws {
        var environment = try KeyDoor(renderMode: .human)
        _ = try environment.reset(seed: 1)
        guard case .other(let value) = try environment.render() else {
            Issue.record("Expected a snapshot render output")
            return
        }
        #expect(value is KeyDoorSnapshot)
    }

    @Test
    func qLearningAgentFindsTheShortestRoute() async throws {
        let environment = try await Gymnazo.make("KeyDoor", options: ["size": 6])
        let agent = try TabularAgent(
            env: environment,
            updateRule: .qLearning,
            config: TabularConfig(learningRate: 1, epsilonDecay: 0.8),
            seed: 7
        )
        try await agent.learn(totalTimesteps: 3_000, callbacks: nil as LearnCallbacks?)

        var typed = try KeyDoorValueEnvironment(size: 6)
        var state = try typed.resetValue(seed: 1).observation
        var steps = 0
        var solved = false
        while steps < 50, !solved {
            let action = await agent.predict(state: Int32(state))
            let step = try typed.stepValue(Int(action))
            state = step.observation
            solved = step.terminated
            steps += 1
        }
        #expect(solved)
        #expect(steps == 14)
    }
}
