import MLX
import Testing

@testable import Gymnazo

/// Rewards action 1 and ends each episode after 4 steps.
private struct ShortEnvironment: ValueEnvironment {
    let valueObservationSpace: BoxValueSpace
    let valueActionSpace: DiscreteValueSpace
    let onClose: @Sendable () -> Void
    private var steps = 0

    init(size: Int = 2, onClose: @escaping @Sendable () -> Void = {}) throws {
        valueObservationSpace = try BoxValueSpace(low: 0, high: 10, shape: [size])
        valueActionSpace = try DiscreteValueSpace(n: 2)
        self.onClose = onClose
    }

    mutating func resetValue(
        seed _: UInt64?, options _: ValueResetOptions?
    ) throws -> ValueReset<TensorValue<Float>> {
        steps = 0
        return ValueReset(observation: try observation())
    }

    mutating func stepValue(_ action: Int) throws -> ValueStep<TensorValue<Float>> {
        steps += 1
        return ValueStep(
            observation: try observation(), reward: Double(action), terminated: steps == 4,
            truncated: false, info: ["is_success": .bool(true)])
    }

    mutating func close() { onClose() }

    private func observation() throws -> TensorValue<Float> {
        let shape = valueObservationSpace.shape
        return try TensorValue([Float](repeating: Float(steps), count: shape[0]), shape: shape)
    }
}

@Suite("Evaluating on another environment", .serialized)
struct AgentEvaluationTests {
    @Test
    func everyAgentEvaluatesOnTypedAndArrayEnvironments() async throws {
        let dqn = try DQN(env: ValueEnvAdapter(ShortEnvironment()), seed: 1)
        let ppo = try PPO(env: ValueEnvAdapter(ShortEnvironment()), seed: 1)
        let sac = try SAC(env: Pendulum(), seed: 1)
        let td3 = try TD3(env: Pendulum(), seed: 1)
        let table = try TabularAgent(
            env: ValueEnvAdapter(FrozenLakeValueEnvironment()), updateRule: .qLearning, seed: 1)

        for result in [
            try await dqn.evaluate(on: ShortEnvironment(), episodes: 3),
            try await dqn.evaluate(on: ValueEnvAdapter(ShortEnvironment()), episodes: 3),
            try await ppo.evaluate(on: ShortEnvironment(), episodes: 3),
        ] {
            #expect(result.episodeLengths == [4, 4, 4])
            #expect(result.successRate == 1)
        }
        let pendulum = try PendulumValueEnvironment().timeLimited(5)
        #expect(try await sac.evaluate(on: pendulum, episodes: 2).episodeLengths == [5, 5])
        #expect(try await td3.evaluate(on: pendulum, episodes: 2).episodeLengths == [5, 5])
        let lake = try FrozenLakeValueEnvironment().timeLimited(20)
        #expect(try await table.evaluate(on: lake).episodeLengths.count == 10)
    }

    @Test
    func evaluationNeedsNoAttachedEnvironmentAndClosesItsOwn() async throws {
        let agent = try DQN(
            observationSpace: Box(low: 0, high: 10, shape: [2]), actionSpace: Discrete(n: 2),
            seed: 1)
        try await confirmation { closed in
            _ = try await agent.evaluate(on: ShortEnvironment { closed() }, episodes: 1)
        }
        await #expect(throws: GymnazoError.self) { try await agent.evaluate(episodes: 1) }
    }

    @Test
    func environmentsThatDoNotFitThrow() async throws {
        let agent = try DQN(env: ValueEnvAdapter(ShortEnvironment()), seed: 1)
        await #expect(throws: GymnazoError.self) {
            try await agent.evaluate(on: ShortEnvironment(size: 3))
        }
        await #expect(throws: GymnazoError.self) {
            try await agent.evaluate(on: PendulumValueEnvironment())
        }
        #expect(try await agent.evaluate(on: ShortEnvironment()).meanEpisodeLength == 4)
    }

    @Test
    func normalizationUsesTheTrainingStatistics() throws {
        var training = try NormalizeObservation(env: ValueEnvAdapter(ShortEnvironment()))
        _ = try training.reset(seed: 1)
        for _ in 0..<4 { _ = try training.step(MLXArray(Int32(1))) }

        var env: any Env = try NormalizeObservation(env: ValueEnvAdapter(ShortEnvironment()))
        let updates = try NormalizationCheckpoint.fixStatistics(of: &env, to: training)
        #expect(updates == [true])
        let evaluation = env.wrapper(of: NormalizeObservation.self)
        #expect(evaluation?.statistics == training.statistics)
        #expect(evaluation?.updateRunningMean == false)
    }
}
