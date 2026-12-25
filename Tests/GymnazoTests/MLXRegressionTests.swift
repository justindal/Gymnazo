import MLX
import MLXNN
import Testing

@testable import Gymnazo

extension TD3 {
    fileprivate var networksAreInEvaluationMode: Bool {
        [actor, critic, targetActor, targetCritic].allSatisfy { network in
            network.modules().allSatisfy { !$0.training }
        }
    }
}

@Suite("MLX regressions", .serialized)
struct MLXRegressionTests {
    private var vectorSpace: Box { Box(low: -1, high: 1, shape: [3]) }
    private var torque: Box { Box(low: -2, high: 2, shape: [2]) }

    private func floats(_ array: MLXArray) -> [Float] {
        array.asType(.float32).asArray(Float.self)
    }

    // MARK: gSDE and compiled training

    @Test
    func sacNoiseScaleLearnsFromSampledActions() throws {
        let actor = try SACActor(
            observationSpace: vectorSpace, actionSpace: torque, netArch: .shared([16]),
            useSDE: true, initializationKey: MLX.key(3)
        )
        let obs = MLXArray([0.5, -0.25, 0.75, -0.5, 0.25, 1] as [Float], [2, 3])

        let first = actor.sampleActionLogProb(obs: obs, key: MLX.key(1)).0
        let second = actor.sampleActionLogProb(obs: obs, key: MLX.key(2)).0
        #expect(floats(first) != floats(second))

        // The gradient of the actions alone, as the critic would pass it back.
        let gradient = valueAndGrad(model: actor) { (model: SACActor, args: [MLXArray]) -> [MLXArray] in
            [model.sampleActionLogProb(obs: args[0], key: args[1]).0.sum()]
        }
        let gradients = Dictionary(
            uniqueKeysWithValues: gradient(actor, [obs, MLX.key(4)]).1.flattened())
        let noiseScale = try #require(gradients["sdeLogStd"])
        #expect(MLX.abs(noiseScale).sum().item(Float.self) > 0)
    }

    @Test
    @MainActor
    func gSDETrainingIsCompiledAndSeeded() async throws {
        func sac() throws -> SAC {
            try SAC(
                env: SeededContinuousTrainingEnvironment(),
                networksConfig: SACNetworksConfig(
                    actor: SACActorConfig(
                        netArch: .shared([16]), featuresExtractor: .flatten, useSDE: true),
                    critic: SACCriticConfig(netArch: [16], featuresExtractor: .flatten)
                ),
                config: OffPolicyConfig(bufferSize: 32, learningStarts: 0, batchSize: 2),
                seed: 43
            )
        }
        let (firstSAC, secondSAC) = try (sac(), sac())
        let initialCritic = await firstSAC.criticTargetParameterValues()
        try await firstSAC.learn(totalTimesteps: 12, callbacks: nil)
        try await secondSAC.learn(totalTimesteps: 12, callbacks: nil)
        let critic = await firstSAC.criticTargetParameterValues()
        let secondCritic = await secondSAC.criticTargetParameterValues()
        #expect(critic == secondCritic)
        #expect(critic != initialCritic && critic.allSatisfy(\.isFinite))

        func ppo() throws -> PPO {
            try PPO(
                env: SeededContinuousTrainingEnvironment(),
                policyConfig: PPOPolicyConfig(netArch: .shared([16]), featuresExtractor: .flatten),
                config: PPOConfig(nSteps: 4, batchSize: 2, nEpochs: 2, useSDE: true),
                seed: 43
            )
        }
        let (firstPPO, secondPPO) = try (ppo(), ppo())
        let initialPolicy = await firstPPO.policyParameterValues()
        try await firstPPO.learn(totalTimesteps: 12, callbacks: nil)
        try await secondPPO.learn(totalTimesteps: 12, callbacks: nil)
        let policy = await firstPPO.policyParameterValues()
        let secondPolicy = await secondPPO.policyParameterValues()
        #expect(policy == secondPolicy)
        #expect(policy != initialPolicy && policy.allSatisfy(\.isFinite))
    }

    @Test(arguments: [true, false])
    func everyTrainedExtractorParameterGetsAGradient(shared: Bool) throws {
        let imageSpace = Box(low: 0, high: 1, shape: [36, 36, 1])
        let policy = try PPOPolicy(
            observationSpace: imageSpace, actionSpace: Discrete(n: 2), netArch: .shared([8]),
            featuresExtractor: .natureCNN(featuresDim: 8), shareFeatureExtractor: shared,
            initializationKey: MLX.key(5)
        )
        let gradient = valueAndGrad(model: policy) {
            (model: PPOPolicy, args: [MLXArray]) -> [MLXArray] in
            let (values, logProb, _) = model.evaluateActions(obs: args[0], actions: args[1])
            return [values.sum() + logProb.sum()]
        }
        let obs = MLX.uniform(Float(0)..<1, [2, 36, 36, 1], key: MLX.key(1))
        let gradients = gradient(policy, [obs, MLXArray([0, 1] as [Int32])]).1.flattened()

        let extractors = Set(
            gradients.compactMap { $0.0.split(separator: ".").first.map(String.init) }
        ).filter { $0.hasSuffix("Extractor") }
        #expect(
            extractors
                == (shared ? ["featuresExtractor"] : ["piFeatureExtractor", "vfFeatureExtractor"]))
        for (name, value) in gradients {
            #expect(MLX.abs(value).max().item(Float.self) > 0, "\(name) is never used")
        }
    }

    @Test(arguments: [true, false])
    func criticTrainsOnlyItsOwnExtractor(shared: Bool) throws {
        let critic = try SACCritic(
            observationSpace: Box(low: 0, high: 1, shape: [36, 36, 1]), actionSpace: torque,
            netArch: [8],
            featuresExtractor: FeaturesExtractorConfig.natureCNN(featuresDim: 8).make(
                observationSpace: Box(low: 0, high: 1, shape: [36, 36, 1]), normalizeImages: true),
            shareFeaturesExtractor: shared
        )
        func hasExtractor(_ parameters: ModuleParameters) -> Bool {
            parameters.flattened().contains { $0.0.hasPrefix("featuresExtractor.") }
        }
        #expect(hasExtractor(critic.trainableParameters()) == !shared)
        #expect(hasExtractor(critic.parameters()))
    }

    @Test
    @MainActor
    func trainingLeavesTD3InEvaluationMode() async throws {
        let agent = try TD3(
            env: SeededContinuousTrainingEnvironment(),
            policyConfig: TD3PolicyConfig(netArch: .shared([8]), featuresExtractor: .flatten),
            config: OffPolicyConfig(bufferSize: 32, learningStarts: 0, batchSize: 2), seed: 43
        )
        // The first update trains only the critic, and later ones train the actor too.
        for totalTimesteps in [2, 8] {
            try await agent.learn(totalTimesteps: totalTimesteps, callbacks: nil)
            #expect(await agent.networksAreInEvaluationMode)
        }
    }

    @Test
    func compiledEvaluationLeavesTheActionDistributionReadable() throws {
        let policy = try PPOPolicy(
            observationSpace: vectorSpace, actionSpace: torque, netArch: .shared([8]),
            initializationKey: MLX.key(5)
        )
        let obs = MLXArray([0.5, -0.25, 0.75] as [Float], [1, 3])
        let actions = policy.forward(obs: obs, deterministic: true, key: nil).actions
        let before = floats(policy.actionDist.mode())

        let step = compile(inputs: [policy], outputs: [policy]) {
            (args: [MLXArray]) -> [MLXArray] in
            [policy.evaluateActions(obs: args[0], actions: args[1]).1]
        }
        eval(step([obs * 2, actions]))

        #expect(floats(policy.actionDist.mode()) == before)
    }

    @Test(arguments: [false, true])
    func everyTrainedSACActorParameterGetsAGradient(useSDE: Bool) throws {
        let actor = try SACActor(
            observationSpace: vectorSpace, actionSpace: torque, netArch: .shared([16]),
            useSDE: useSDE, initializationKey: MLX.key(3)
        )
        let gradient = valueAndGrad(model: actor) {
            (model: SACActor, args: [MLXArray]) -> [MLXArray] in
            let (actions, logProb) = model.sampleActionLogProb(obs: args[0], key: args[1])
            return [actions.sum() + logProb.sum()]
        }
        let obs = MLXArray([0.5, -0.25, 0.75, -0.5, 0.25, 1] as [Float], [2, 3])
        let gradients = gradient(actor, [obs, MLX.key(4)]).1.flattened()

        #expect(gradients.contains { $0.0 == "sdeLogStd" } == useSDE)
        for (name, value) in gradients {
            #expect(MLX.abs(value).max().item(Float.self) > 0, "\(name) is never used")
        }
    }

    @Test(arguments: [(true, false), (true, true), (false, false)])
    func everyTrainedPPOParameterGetsAGradient(continuous: Bool, useSDE: Bool) throws {
        let policy = try PPOPolicy(
            observationSpace: vectorSpace, actionSpace: continuous ? torque : Discrete(n: 2),
            netArch: .shared([8]), useSDE: useSDE, initializationKey: MLX.key(5)
        )
        let gradient = valueAndGrad(model: policy) {
            (model: PPOPolicy, args: [MLXArray]) -> [MLXArray] in
            let (values, logProb, _) = model.evaluateActions(obs: args[0], actions: args[1])
            return [values.sum() + logProb.sum()]
        }
        let obs = MLXArray([0.5, -0.25, 0.75, -0.5, 0.25, 1] as [Float], [2, 3])
        let actions =
            continuous
            ? MLXArray([0.5, -0.5, 1, 0.25] as [Float], [2, 2]) : MLXArray([0, 0] as [Int32])
        let gradients = gradient(policy, [obs, actions]).1.flattened()

        let names = Set(gradients.map(\.0))
        #expect(names.contains("diagLogStd") == (continuous && !useSDE))
        #expect(names.contains("sdeLogStd") == useSDE)
        for (name, value) in gradients {
            #expect(MLX.abs(value).max().item(Float.self) > 0, "\(name) is never used")
        }
    }

    @Test(arguments: [false, true])
    func compiledPPOSamplingMatchesForward(continuous: Bool) throws {
        let policy = try PPOPolicy(
            observationSpace: vectorSpace, actionSpace: continuous ? torque : Discrete(n: 3),
            netArch: .shared([8]), initializationKey: MLX.key(5)
        )
        let obs = MLXArray([0.5, -0.25, 0.75, -0.5, 0.25, 1] as [Float], [2, 3])
        let expected = policy.forward(obs: obs, key: MLX.key(4))
        let mode = floats(policy.actionDist.mode())

        let sample = compile(inputs: [policy]) { (args: [MLXArray]) -> [MLXArray] in
            let output = policy.sample(obs: args[0], key: args[1])
            return [output.actions, output.values, output.logProb]
        }
        let output = sample([obs * 2, MLX.key(6)])
        let repeated = sample([obs, MLX.key(4)])
        eval(output + repeated)

        for (value, expected) in zip(
            repeated, [expected.actions, expected.values, expected.logProb])
        {
            #expect(value.shape == expected.shape)
            #expect(MLX.allClose(value, expected).item(Bool.self))
        }
        #expect(floats(policy.actionDist.mode()) == mode)
    }

    // MARK: Policies and distributions

    @Test(arguments: [false, true])
    func ppoLogStdCanBeReplaced(useSDE: Bool) throws {
        let policy = try PPOPolicy(
            observationSpace: vectorSpace, actionSpace: torque, netArch: .shared([8]),
            useSDE: useSDE
        )
        let shape = try #require(policy.logStd).shape
        policy.logStd = MLX.full(shape, values: MLXArray(-0.5 as Float))

        let updated = try #require(policy.logStd)
        #expect(updated.shape == shape)
        #expect(floats(updated).allSatisfy { $0 == -0.5 })
        let name = useSDE ? "sdeLogStd" : "diagLogStd"
        let parameters = Dictionary(uniqueKeysWithValues: policy.parameters().flattened())
        let parameter = try #require(parameters[name])
        #expect(floats(parameter) == floats(updated))
    }

    @Test
    func bernoulliLogProbStaysFiniteForLargeLogits() {
        let distribution = BernoulliDistribution(actionDim: 2)
            .probaDistribution(actionLogits: MLXArray([200, -200] as [Float], [1, 2]))

        #expect(floats(distribution.logProb(MLXArray([1, 0] as [Float], [1, 2]))) == [0])
        #expect(floats(distribution.logProb(MLXArray([0, 1] as [Float], [1, 2]))) == [-400])
    }

    @Test
    @MainActor
    func stochasticActionsFollowTheSeed() async throws {
        let observation: [Float] = [0.5, -0.25, 0.75]
        func sac() throws -> SAC {
            try SAC(
                observationSpace: vectorSpace, actionSpace: torque,
                networksConfig: SACNetworksConfig(
                    actor: SACActorConfig(netArch: .shared([16])),
                    critic: SACCriticConfig(netArch: [16])),
                seed: 11
            )
        }
        func ppo() throws -> PPO {
            try PPO(
                observationSpace: vectorSpace, actionSpace: torque,
                policyConfig: PPOPolicyConfig(netArch: .shared([16])), seed: 11
            )
        }
        let (firstSAC, secondSAC) = try (sac(), sac())
        let (firstPPO, secondPPO) = try (ppo(), ppo())
        var sacActions: [PolicyAction] = []
        var ppoActions: [PolicyAction] = []
        for _ in 0..<3 {
            let sacAction = try await firstSAC.act(observation: observation, deterministic: false)
            let sameSACAction = try await secondSAC.act(observation: observation, deterministic: false)
            #expect(sacAction == sameSACAction)
            sacActions.append(sacAction)

            let ppoAction = try await firstPPO.act(observation: observation, deterministic: false)
            let samePPOAction = try await secondPPO.act(observation: observation, deterministic: false)
            #expect(ppoAction == samePPOAction)
            ppoActions.append(ppoAction)
        }
        #expect(sacActions[0] != sacActions[1] && sacActions[1] != sacActions[2])
        #expect(ppoActions[0] != ppoActions[1] && ppoActions[1] != ppoActions[2])
    }

    @Test
    @MainActor
    func agentsActOnMaterializedObservations() async throws {
        let dqn = try DQN(
            observationSpace: Box(low: 0, high: 1, shape: [36, 36, 1]),
            actionSpace: Discrete(n: 3),
            policyConfig: DQNPolicyConfig(
                netArch: [16], featuresExtractor: .natureCNN(featuresDim: 16)),
            seed: 7
        )
        let frame = MLX.uniform(0.0..<1.0, [36, 36, 1], key: MLX.key(8)).materialized()
        let frameValue = try TensorValue(floats(frame), shape: frame.shape)
        let discrete = try await dqn.act(observation: frame).item(Int32.self)
        let typedDiscrete = try await dqn.act(observations: [frameValue])
        #expect(typedDiscrete == [.discrete(Int(discrete))])

        let vector = MLXArray([0.5, -0.25, 0.75] as [Float]).materialized()
        let ppo = try PPO(observationSpace: vectorSpace, actionSpace: torque, seed: 7)
        let sac = try SAC(observationSpace: vectorSpace, actionSpace: torque, seed: 7)
        let td3 = try TD3(observationSpace: vectorSpace, actionSpace: torque, seed: 7)
        let typed = [
            try await ppo.act(observation: floats(vector)),
            try await sac.act(observation: floats(vector)),
            try await td3.act(observation: floats(vector)),
        ]
        let materialized = [
            try await ppo.act(observation: vector),
            try await sac.act(observation: vector),
            try await td3.act(observation: vector),
        ]
        #expect(typed == materialized.map { .continuous(floats($0)) })
    }

    // MARK: Replay buffer

    private func replay(size: Int) throws -> ReplayBuffer {
        try ReplayBuffer(
            observationSpace: Box(low: -1000, high: 1000, shape: [1]),
            actionSpace: Discrete(n: 2),
            config: .init(bufferSize: size, handleTimeoutTermination: false, seed: 1)
        )
    }

    private func add(_ value: Float, to buffer: inout ReplayBuffer) throws {
        try buffer.add(
            obs: MLXArray([value]), action: MLXArray(Int32(0)), reward: MLXArray(value),
            nextObs: MLXArray([value + 1]), terminated: false, truncated: false)
    }

    @Test
    func replayCopiesDoNotShareWrites() throws {
        var original = try replay(size: 4)
        try add(1, to: &original)
        var copy = original
        try add(2, to: &copy)
        try add(3, to: &original)

        #expect(floats(original.rewards) == [1, 3, 0, 0])
        #expect(floats(copy.rewards) == [1, 2, 0, 0])
        #expect(floats(original.observations) == [1, 3, 0, 0])
        #expect(floats(copy.observations) == [1, 2, 0, 0])

        var batched = original
        try batched.addBatch(
            obs: MLXArray([7, 8] as [Float], [2, 1]),
            actions: MLX.zeros([2, 1]), rewards: MLXArray([7, 8] as [Float]),
            nextObs: MLXArray([8, 9] as [Float], [2, 1]),
            terminations: [false, false], truncations: [false, false])
        #expect(floats(original.rewards) == [1, 3, 0, 0])
        #expect(floats(batched.rewards) == [1, 3, 7, 8])
    }

    @Test
    func replayKeepsEveryTransitionAcrossPeriodicEvaluation() throws {
        var buffer = try replay(size: 300)
        for value in 0..<300 { try add(Float(value), to: &buffer) }

        #expect(floats(buffer.rewards) == (0..<300).map(Float.init))
        let nextObservations = try #require(buffer.nextObservations)
        #expect(floats(nextObservations) == (1...300).map(Float.init))
    }

    // MARK: Spaces and utilities

    @Test
    func multiDiscreteSamplesNegativeStartsEvenly() {
        let samples = MultiDiscrete([3], start: [-2]).sampleBatch(key: MLX.key(9), count: 3_000)
        let counts = Dictionary(grouping: samples.asArray(Int32.self)) { $0 }.mapValues(\.count)

        #expect(Set(counts.keys) == [-2, -1, 0])
        #expect(counts.values.allSatisfy { (850...1_150).contains($0) })
    }

    @Test
    func float64SpacesAreRejected() {
        #expect(throws: GymnazoError.self) {
            try DtypeObservation.transformedSpace(Discrete(n: 2), dtype: .float64)
        }
        let descriptor = SpaceDescriptor(
            kind: .box, shape: [1], low: [0], high: [1], dtype: "float64")
        #expect(throws: PersistenceError.self) { try descriptor.makeSpace() }
    }

    @Test
    func runningStatisticsKeepCountingPastFloatPrecision() throws {
        let statistics = RunningMeanStdMLX(shape: [1])
        try statistics.setStatistics(.init(mean: [0], varSum: [1], count: 16_777_216))
        statistics.update(MLXArray([1] as [Float]))
        #expect(statistics.count == 16_777_217)
        statistics.update(batch: MLXArray([1, 1, 1] as [Float], [3, 1]))
        #expect(statistics.statistics.count == 16_777_220)
    }

    @Test
    func singletonValueReadsAnyShapeWithOneElement() {
        #expect(MLXArray(Int32(4)).singletonValue(Int32.self) == 4)
        #expect(MLXArray([Int32(5)], [1, 1]).singletonValue(Int32.self) == 5)
        #expect(MLXArray([2.0] as [Float]).singletonValue(Int32.self) == 2)
    }
}
