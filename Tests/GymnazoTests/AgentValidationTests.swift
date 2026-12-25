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
}
