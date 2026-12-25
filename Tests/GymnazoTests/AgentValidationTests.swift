import MLX
import Testing

@testable import Gymnazo

private struct FixedObservationEnvironment: Env {
    let observationSpace: any Space
    let actionSpace: any Space
    let observation: MLXArray
    var spec: EnvSpec?
    var renderMode: RenderMode?
    private var stepCount = 0

    init(
        _ observationSpace: any Space, observation: MLXArray, actionSpace: any Space = Discrete(n: 2)
    ) {
        self.observationSpace = observationSpace
        self.observation = observation
        self.actionSpace = actionSpace
    }

    mutating func reset(seed _: UInt64?, options _: EnvOptions?) throws -> Reset {
        stepCount = 0
        return Reset(obs: observation)
    }

    mutating func step(_: MLXArray) throws -> Step {
        stepCount += 1
        return Step(obs: observation, reward: 1, terminated: stepCount == 3, truncated: false)
    }
}

/// Returns an observation of the wrong size from the third step on.
private struct ShrinkingObservationEnvironment: Env {
    let observationSpace: any Space = Box(low: -1, high: 1, shape: [3])
    let actionSpace: any Space
    var spec: EnvSpec?
    var renderMode: RenderMode?
    private var stepCount = 0

    init(continuous: Bool) { actionSpace = continuous ? torque() : Discrete(n: 2) }

    mutating func reset(seed _: UInt64?, options _: EnvOptions?) throws -> Reset {
        stepCount = 0
        return Reset(obs: MLXArray.zeros([3]))
    }

    mutating func step(_: MLXArray) throws -> Step {
        stepCount += 1
        return Step(
            obs: MLXArray.zeros([stepCount < 3 ? 3 : 2]), reward: 1, terminated: false,
            truncated: false)
    }
}

// Agents take ownership of their spaces and environments, so each one gets its own.

private func vector() -> Box { Box(low: -1, high: 1, shape: [3]) }

private func torque() -> Box { Box(low: -1, high: 1, shape: [1]) }

private func compositeDict() -> Dict {
    Dict(["position": Box(low: -1, high: 1, shape: [2]), "kind": Discrete(n: 3)])
}

private func compositeEnvironment() -> FixedObservationEnvironment {
    // Packed in key order: kind 2, then the position.
    FixedObservationEnvironment(
        compositeDict(), observation: MLXArray([2, 0.5, -0.5] as [Float]))
}

private func smallImage() -> FixedObservationEnvironment {
    FixedObservationEnvironment(
        Box(low: 0, high: 1, shape: [8, 8, 2]), observation: MLXArray.zeros([8, 8, 2]))
}

private enum CompositeSpace: CaseIterable {
    case dict, tuple, oneOf

    func make() -> any Space {
        switch self {
        case .dict: compositeDict()
        case .tuple: Tuple(vector(), Discrete(n: 2))
        case .oneOf: OneOf(vector(), torque())
        }
    }
}

/// Mistakes that MLX would answer by stopping the process have to throw before they reach it.
@Suite("Agent validation", .serialized)
struct AgentValidationTests {
    private let smallPPO = PPOConfig(nSteps: 8, batchSize: 4, nEpochs: 1)

    // MARK: Observations passed to act

    @Test
    func actRejectsObservationsOfTheWrongLength() async throws {
        let dqn = try DQN(observationSpace: vector(), actionSpace: Discrete(n: 2), seed: 1)
        let ppo = try PPO(observationSpace: vector(), actionSpace: torque(), seed: 1)
        let sac = try SAC(observationSpace: vector(), actionSpace: torque(), seed: 1)
        let td3 = try TD3(observationSpace: vector(), actionSpace: torque(), seed: 1)
        let expected = GymnazoError.invalidState(
            "Expected an observation with shape [3], got [2].")

        await #expect(throws: expected) { try await dqn.act(observation: [0, 0]) }
        await #expect(throws: expected) { try await ppo.act(observation: [0, 0]) }
        await #expect(throws: expected) { try await sac.act(observation: [0, 0]) }
        await #expect(throws: expected) { try await td3.act(observation: [0, 0]) }
        await #expect(throws: GymnazoError.self) { try await dqn.act(observation: []) }

        let short = MLXArray.zeros([2]).materialized()
        await #expect(throws: expected) { _ = try await dqn.act(observation: short) }
        await #expect(throws: expected) { _ = try await ppo.act(observation: short) }
        await #expect(throws: expected) { _ = try await sac.act(observation: short) }
        await #expect(throws: expected) { _ = try await td3.act(observation: short) }

        let batch = [try TensorValue<Float>([0, 0], shape: [2])]
        await #expect(throws: GymnazoError.self) { try await dqn.act(observations: batch) }
        await #expect(throws: GymnazoError.self) { try await ppo.act(observations: batch) }
        await #expect(throws: GymnazoError.self) { try await sac.act(observations: batch) }
        await #expect(throws: GymnazoError.self) { try await td3.act(observations: batch) }

        _ = try await dqn.act(observation: [0, 0, 0])
        _ = try await ppo.act(observation: [0, 0, 0])
    }

    @Test
    func actTakesFlatValuesForImages() async throws {
        let dqn = try DQN(
            observationSpace: Box(low: 0, high: 1, shape: [36, 36, 1]),
            actionSpace: Discrete(n: 3),
            policyConfig: DQNPolicyConfig(
                netArch: [16], featuresExtractor: .natureCNN(featuresDim: 16)),
            seed: 7
        )
        let values = (0..<(36 * 36)).map { Float($0 % 7) / 7 }
        let single = try await dqn.act(observation: values)
        let batched = try await dqn.act(
            observations: [TensorValue(values, shape: [36, 36, 1])])
        #expect(batched == [single])
    }

    // MARK: Observation spaces

    @Test(arguments: CompositeSpace.allCases)
    fileprivate func algorithmsRejectCompositeObservations(space: CompositeSpace) throws {
        #expect(throws: GymnazoError.self) {
            try DQN(observationSpace: space.make(), actionSpace: Discrete(n: 2))
        }
        #expect(throws: GymnazoError.self) {
            try PPO(observationSpace: space.make(), actionSpace: torque())
        }
        #expect(throws: GymnazoError.self) {
            try SAC(observationSpace: space.make(), actionSpace: torque())
        }
        #expect(throws: GymnazoError.self) {
            try TD3(observationSpace: space.make(), actionSpace: torque())
        }
    }

    @Test
    func flattenedCompositeObservationsTrain() async throws {
        var flat = try compositeEnvironment().observationsFlattened()
        #expect(flat.observationSpace.shape == [5])
        #expect(try flat.reset().obs.asArray(Float.self) == [0, 0, 1, 0.5, -0.5])

        let ppo = try PPO(
            env: compositeEnvironment().observationsFlattened(),
            config: smallPPO, seed: 1)
        try await ppo.learn(totalTimesteps: 16, callbacks: nil)
        #expect(await ppo.numTimesteps == 16)
    }

    @Test
    func flattenedBlackjackTrains() async throws {
        let dqn = try DQN(
            env: try await Gymnazo.make("Blackjack").observationsFlattened(),
            policyConfig: DQNPolicyConfig(netArch: [8]),
            config: DQNConfig(bufferSize: 64, learningStarts: 0, batchSize: 4), seed: 1)
        try await dqn.learn(totalTimesteps: 16, callbacks: nil)
        #expect(await dqn.numTimesteps == 16)
    }

    @Test
    func algorithmsTrainOnMatrixObservations() async throws {
        let matrix = FixedObservationEnvironment(
            Box(low: 0, high: 1, shape: [4, 5]), observation: MLXArray.zeros([4, 5]))
        let ppo = try PPO(env: matrix, config: smallPPO, seed: 1)
        try await ppo.learn(totalTimesteps: 16, callbacks: nil)
        #expect(await ppo.numTimesteps == 16)

        #expect(throws: GymnazoError.self) { try PPO(env: smallImage()) }
        let dqn = try DQN(
            env: smallImage(),
            policyConfig: DQNPolicyConfig(netArch: [8], featuresExtractor: .flatten),
            config: DQNConfig(bufferSize: 64, learningStarts: 0, batchSize: 4), seed: 1)
        try await dqn.learn(totalTimesteps: 16, callbacks: nil)
        #expect(await dqn.numTimesteps == 16)
    }

    // MARK: Environments

    @Test
    func trainingRejectsObservationsThatDoNotFitTheSpace() async throws {
        let ppo = try PPO(
            env: FixedObservationEnvironment(vector(), observation: MLXArray.zeros([2])),
            config: smallPPO)
        await #expect(throws: GymnazoError.self) {
            try await ppo.learn(totalTimesteps: 8, callbacks: nil)
        }
        await #expect(throws: GymnazoError.self) { try await ppo.evaluate(episodes: 1) }
    }

    @Test
    func agentsRejectDoubleObservations() async throws {
        let ppo = try PPO(
            env: FixedObservationEnvironment(vector(), observation: MLXArray([0.5, 0.0, -0.5])),
            config: smallPPO)
        await #expect(throws: GymnazoError.self) {
            try await ppo.learn(totalTimesteps: 8, callbacks: nil)
        }
        let observation = MLXArray([0.5, 0.0, -0.5]).materialized()
        await #expect(throws: GymnazoError.self) {
            _ = try await ppo.act(observation: observation)
        }
    }

    @Test
    func setEnvRejectsOtherSpaces() async throws {
        let dqn = try DQN(env: CartPole(), seed: 1)
        try await dqn.setEnv(CartPole())
        await #expect(throws: GymnazoError.self) { try await dqn.setEnv(MountainCar()) }
        await #expect(throws: GymnazoError.self) { try await dqn.setEnv(Pendulum()) }

        let tabular = try TabularAgent(
            env: try await Gymnazo.make("FrozenLake"), updateRule: .qLearning)
        await #expect(throws: GymnazoError.self) { try await tabular.setEnv(CartPole()) }
        await #expect(throws: GymnazoError.self) {
            try await tabular.setEnv(try await Gymnazo.make("Taxi"))
        }
    }

    @Test
    func tabularAgentRejectsUnsupportedSpaces() throws {
        #expect(
            throws: GymnazoError.invalidObservationType(
                expected: "Discrete or a Tuple of Discrete spaces", actual: "Box")
        ) {
            try TabularAgent(env: CartPole(), updateRule: .qLearning)
        }
        #expect(throws: GymnazoError.self) {
            try TabularAgent(env: Pendulum(), updateRule: .sarsa)
        }
        #expect(throws: GymnazoError.self) {
            try TabularAgent.stateSpaceInfo(from: Tuple(Discrete(n: 2), vector()))
        }
    }

    // MARK: Settings

    @Test(arguments: [
        OffPolicyConfig(bufferSize: 0),
        OffPolicyConfig(batchSize: 0),
        OffPolicyConfig(learningStarts: -1),
        OffPolicyConfig(tau: 7),
        OffPolicyConfig(tau: .nan),
        OffPolicyConfig(gamma: -5),
        OffPolicyConfig(gradientSteps: .fixed(0)),
        OffPolicyConfig(targetUpdateInterval: 0),
        OffPolicyConfig(optimizeMemoryUsage: true),
    ])
    func offPolicyAlgorithmsRejectInvalidSettings(config: OffPolicyConfig) throws {
        #expect(throws: GymnazoError.self) {
            try SAC(observationSpace: vector(), actionSpace: torque(), config: config)
        }
        #expect(throws: GymnazoError.self) {
            try TD3(observationSpace: vector(), actionSpace: torque(), config: config)
        }
    }

    @Test
    func sacRejectsAnEmptyCriticEnsemble() throws {
        #expect(throws: GymnazoError.self) {
            try SAC(
                observationSpace: vector(), actionSpace: torque(),
                networksConfig: SACNetworksConfig(critic: SACCriticConfig(nCritics: 0)))
        }
    }

    // MARK: Observations during a run

    @Test
    func trainingRejectsObservationsThatChangeSize() async throws {
        let offPolicy = OffPolicyConfig(bufferSize: 64, learningStarts: 0, batchSize: 2)
        let dqn = try DQN(
            env: ShrinkingObservationEnvironment(continuous: false),
            config: DQNConfig(bufferSize: 64, learningStarts: 0, batchSize: 2))
        let ppo = try PPO(env: ShrinkingObservationEnvironment(continuous: false), config: smallPPO)
        let sac = try SAC(env: ShrinkingObservationEnvironment(continuous: true), config: offPolicy)
        let td3 = try TD3(env: ShrinkingObservationEnvironment(continuous: true), config: offPolicy)
        await #expect(throws: GymnazoError.self) {
            try await dqn.learn(totalTimesteps: 8, callbacks: nil)
        }
        await #expect(throws: GymnazoError.self) {
            try await ppo.learn(totalTimesteps: 8, callbacks: nil)
        }
        await #expect(throws: GymnazoError.self) {
            try await sac.learn(totalTimesteps: 8, callbacks: nil)
        }
        await #expect(throws: GymnazoError.self) {
            try await td3.learn(totalTimesteps: 8, callbacks: nil)
        }
        await #expect(throws: GymnazoError.self) { try await dqn.evaluate(episodes: 1) }
        await #expect(throws: GymnazoError.self) { try await ppo.evaluate(episodes: 1) }
        await #expect(throws: GymnazoError.self) { try await sac.evaluate(episodes: 1) }
        await #expect(throws: GymnazoError.self) { try await td3.evaluate(episodes: 1) }
    }

    @Test
    func policyEvaluationRejectsObservationsThatChangeSize() throws {
        let policy = try DQNPolicy(
            observationSpace: vector(), nActions: 2, config: DQNPolicyConfig(netArch: [8]))
        var environment: any Env = ShrinkingObservationEnvironment(continuous: false)
        #expect(throws: GymnazoError.self) {
            try evaluatePolicy(policy: policy, env: &environment, nEvalEpisodes: 1)
        }
    }

    // MARK: Action spaces

    @Test
    func agentsRejectActionsThatDoNotStartAtZero() throws {
        func environment(_ actionSpace: any Space) -> FixedObservationEnvironment {
            FixedObservationEnvironment(
                vector(), observation: MLXArray.zeros([3]), actionSpace: actionSpace)
        }
        #expect(throws: GymnazoError.self) { try DQN(env: environment(Discrete(n: 2, start: 1))) }
        #expect(throws: GymnazoError.self) { try PPO(env: environment(Discrete(n: 2, start: 1))) }
        #expect(throws: GymnazoError.self) {
            try PPO(env: environment(MultiDiscrete([2, 3], start: [0, 1])))
        }
        #expect(throws: GymnazoError.self) {
            try TabularAgent(
                env: FixedObservationEnvironment(
                    Discrete(n: 3), observation: MLXArray(Int32(0)),
                    actionSpace: Discrete(n: 2, start: 1)),
                updateRule: .qLearning)
        }
        _ = try PPO(env: environment(MultiDiscrete([2, 3])))
    }

    // MARK: Buffers

    @Test
    func buffersRejectInvalidSettings() throws {
        func replay(_ config: ReplayBuffer.Configuration, numEnvs: Int = 1) throws {
            _ = try ReplayBuffer(
                observationSpace: vector(), actionSpace: Discrete(n: 2), config: config,
                numEnvs: numEnvs)
        }
        func rollout(bufferSize: Int, numEnvs: Int) throws {
            _ = try RolloutBuffer(
                bufferSize: bufferSize, observationSpace: vector(), actionSpace: Discrete(n: 2),
                numEnvs: numEnvs)
        }
        try replay(.init(bufferSize: 4))
        try rollout(bufferSize: 4, numEnvs: 1)

        #expect(throws: GymnazoError.self) { try replay(.init(bufferSize: 0)) }
        #expect(throws: GymnazoError.self) { try replay(.init(bufferSize: 4), numEnvs: 0) }
        #expect(throws: GymnazoError.self) {
            try replay(.init(bufferSize: 4, memoryBudgetBytes: 0))
        }
        #expect(throws: GymnazoError.self) {
            try replay(.init(bufferSize: 4, frameStack: .init(size: 1)))
        }
        #expect(throws: GymnazoError.self) {
            try replay(.init(bufferSize: 4, optimizeMemoryUsage: true))
        }
        #expect(throws: GymnazoError.self) {
            try replay(
                .init(bufferSize: 1, optimizeMemoryUsage: true, handleTimeoutTermination: false))
        }
        #expect(throws: GymnazoError.self) { try rollout(bufferSize: 0, numEnvs: 1) }
        #expect(throws: GymnazoError.self) { try rollout(bufferSize: 4, numEnvs: 0) }
    }
}
