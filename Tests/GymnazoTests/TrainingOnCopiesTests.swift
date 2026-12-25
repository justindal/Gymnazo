import MLX
import Testing

@testable import Gymnazo

/// Reports the seed of each reset and counts how often it is closed.
private struct RecordingEnv: Env {
    let actionSpace: any Space = Discrete(n: 2)
    let observationSpace: any Space
    var spec: EnvSpec?
    var renderMode: RenderMode?
    let onClose: @Sendable () -> Void
    private var steps = 0

    init(size: Int = 1, onClose: @escaping @Sendable () -> Void = {}) {
        observationSpace = Box(low: 0, high: 100, shape: [size])
        self.onClose = onClose
    }

    mutating func reset(seed _: UInt64?, options _: EnvOptions?) throws -> Reset {
        steps = 0
        return Reset(obs: MLXArray([Float(0)]))
    }

    mutating func step(_: MLXArray) throws -> Step {
        steps += 1
        return Step(
            obs: MLXArray([Float(steps)]), reward: 1, terminated: steps == 3, truncated: false)
    }

    func close() { onClose() }
}

extension DQN {
    fileprivate func storedObservations() -> (current: [Float], next: [Float]) {
        (
            buffer?.observations.asArray(Float.self) ?? [],
            buffer?.nextObservations?.asArray(Float.self) ?? []
        )
    }
}

@Suite("Training on copies", .serialized)
struct TrainingOnCopiesTests {
    private func cartPoleDQN() throws -> DQN {
        try DQN(
            env: CartPole(), policyConfig: DQNPolicyConfig(netArch: [16]),
            config: DQNConfig(bufferSize: 500, learningStarts: 20, batchSize: 8), seed: 5)
    }

    @Test
    func copiesOfEveryKindTrainTheSameAgent() async throws {
        let typed = try cartPoleDQN()
        try await typed.learn(
            environments: [CartPoleValueEnvironment(), CartPoleValueEnvironment()],
            totalTimesteps: 200)
        let expected = await typed.policyParameterValues()

        let arrays = try cartPoleDQN()
        try await arrays.learn(copies: 2, totalTimesteps: 200) { CartPole() }
        #expect(await arrays.policyParameterValues() == expected)

        let adapted = try cartPoleDQN()
        try await adapted.learn(copies: 2, totalTimesteps: 200) {
            try ValueEnvAdapter(CartPoleValueEnvironment())
        }
        #expect(await adapted.policyParameterValues() == expected)

        let erased = try cartPoleDQN()
        try await erased.learn(
            environments: [
                try await Gymnazo.makeValue("CartPole"), try await Gymnazo.makeValue("CartPole"),
            ], totalTimesteps: 200)
        #expect(await erased.policyParameterValues() == expected)
    }

    @Test
    func ppoTrainsTheSameOnTypedAndArrayCopies() async throws {
        func agent() throws -> PPO {
            try PPO(env: CartPole(), config: PPOConfig(nSteps: 16, batchSize: 8), seed: 5)
        }
        let typed = try agent()
        try await typed.learn(
            environments: [CartPoleValueEnvironment(), CartPoleValueEnvironment()],
            totalTimesteps: 128)
        let arrays = try agent()
        try await arrays.learn(copies: 2, totalTimesteps: 128) { CartPole() }
        #expect(await arrays.policyParameterValues() == typed.policyParameterValues())
    }

    @Test
    func continuousAgentsTrainOnCopies() async throws {
        let config = OffPolicyConfig(bufferSize: 200, learningStarts: 20, batchSize: 8)
        let sac = try SAC(env: Pendulum(), config: config, seed: 1)
        try await sac.learn(copies: 2, totalTimesteps: 60) {
            try await Gymnazo.make("Pendulum")
        }
        #expect(await sac.numTimesteps == 60)
        let td3 = try TD3(env: Pendulum(), config: config, seed: 1)
        try await td3.learn(
            environments: [try await Gymnazo.makeValue("Pendulum")], totalTimesteps: 60)
        #expect(await td3.numTimesteps == 60)
    }

    @Test
    func copiesKeepTheirLastObservationsAndAreClosed() async throws {
        let agent = try DQN(
            observationSpace: Box(low: 0, high: 100, shape: [1]), actionSpace: Discrete(n: 2),
            config: DQNConfig(bufferSize: 8, learningStarts: 8, batchSize: 1), seed: 1)
        try await confirmation(expectedCount: 2) { closed in
            try await agent.learn(copies: 2, totalTimesteps: 8) { RecordingEnv { closed() } }
        }
        let stored = await agent.storedObservations()
        #expect(stored.current == [0, 0, 1, 1, 2, 2, 0, 0])
        #expect(stored.next == [1, 1, 2, 2, 3, 3, 1, 1])
    }

    @Test
    func copiesThatDoNotFitThrow() async throws {
        let agent = try DQN(env: RecordingEnv(), seed: 1)
        await #expect(throws: GymnazoError.self) {
            try await agent.learn(copies: 2, totalTimesteps: 8) { RecordingEnv(size: 2) }
        }
        await #expect(throws: GymnazoError.self) {
            try await agent.learn(copies: 0, totalTimesteps: 8) { RecordingEnv() }
        }
        await #expect(throws: GymnazoError.self) {
            try await agent.learn(
                environments: [try await Gymnazo.makeValue("Pendulum")], totalTimesteps: 8)
        }
        try await agent.learn(copies: 1, totalTimesteps: 8) { RecordingEnv() }
    }

    @Test
    func callbackObjectsRunOnCopies() async throws {
        let agent = try cartPoleDQN()
        let evaluation = EvalCallback(
            evalEnv: CartPole(),
            config: EvalCallbackConfig(evalFreq: 50, nEvalEpisodes: 1, verbose: 0))
        try await agent.learn(copies: 2, totalTimesteps: 100, callbacks: [evaluation]) {
            CartPole()
        }
        #expect(await agent.numTimesteps == 100)
    }

    /// Networks scale `uint8` pixels, so typed pixels have to reach them as `uint8` too.
    @Test
    func typedPixelsKeepTheSpacesDataType() async throws {
        let space = Box(low: 0, high: 255, shape: [2, 2, 1], dtype: .uint8)
        let vector = try TypedTrainingVector([PixelEnvironment()], space: space)
        var copy = vector
        let observations = try await copy.reset(seed: 1, isolation: nil).observations
        #expect(observations.dtype == .uint8)
        #expect(observations.shape == [1, 2, 2, 1])
    }
}

private struct PixelEnvironment: ValueEnvironment {
    let valueObservationSpace: BoxValueSpace
    let valueActionSpace: DiscreteValueSpace

    init() throws {
        valueObservationSpace = try BoxValueSpace(low: 0, high: 255, shape: [2, 2, 1])
        valueActionSpace = try DiscreteValueSpace(n: 2)
    }

    mutating func resetValue(
        seed _: UInt64?, options _: ValueResetOptions?
    ) throws -> ValueReset<TensorValue<Float>> {
        ValueReset(observation: try TensorValue([0, 64, 128, 255], shape: [2, 2, 1]))
    }

    mutating func stepValue(_: Int) throws -> ValueStep<TensorValue<Float>> {
        ValueStep(
            observation: try TensorValue([0, 64, 128, 255], shape: [2, 2, 1]), reward: 0,
            terminated: true, truncated: false)
    }

    mutating func close() {}
}
