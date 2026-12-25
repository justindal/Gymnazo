import Foundation
import MLX
import Testing

@testable import Gymnazo

@Suite("PPO action masks", .serialized)
struct PPOActionMaskTests {
    enum Path: CaseIterable {
        case attached, copies, typed, erased
    }

    private let config = PPOConfig(nSteps: 16, batchSize: 16, nEpochs: 2)

    private func adapter(terminates: Bool = true) throws -> any Env {
        try ValueEnvAdapter(StrictMaskBoxEnvironment(terminates: terminates))
    }

    private func train(
        _ agent: PPO, on path: Path, timesteps: Int, terminates: Bool = true,
        callbacks: LearnCallbacks? = nil
    ) async throws {
        let typed = try (0..<3).map { _ in try StrictMaskBoxEnvironment(terminates: terminates) }
        switch path {
        case .attached:
            try await agent.learn(totalTimesteps: timesteps, callbacks: callbacks)
        case .copies:
            try await agent.learn(copies: 3, totalTimesteps: timesteps, callbacks: callbacks) {
                try ValueEnvAdapter(StrictMaskBoxEnvironment(terminates: terminates))
            }
        case .typed:
            try await agent.learn(
                environments: typed, totalTimesteps: timesteps, callbacks: callbacks)
        case .erased:
            try await agent.learn(
                environments: typed.map { AnyValueEnvironment($0) }, totalTimesteps: timesteps,
                callbacks: callbacks)
        }
    }

    // MARK: Choosing actions

    @Test(arguments: Path.allCases, [true, false])
    func trainingNeverTakesAForbiddenAction(path: Path, terminates: Bool) async throws {
        let agent = try PPO(env: adapter(terminates: terminates), config: config, seed: 3)
        try await train(agent, on: path, timesteps: 192, terminates: terminates)
        #expect(await agent.numTimesteps == 192)
    }

    @Test(arguments: [true, false])
    func evaluationNeverTakesAForbiddenAction(terminates: Bool) async throws {
        let agent = try PPO(env: adapter(terminates: terminates), config: config, seed: 3)
        let evaluation = EvalCallback(
            evalEnv: try adapter(terminates: terminates),
            config: EvalCallbackConfig(evalFreq: 20, nEvalEpisodes: 2, verbose: 0))
        try await agent.learn(totalTimesteps: 64, callbacks: [evaluation])

        let environment = try StrictMaskBoxEnvironment(terminates: terminates)
        let lengths = [Int](repeating: StrictMaskModel.episodeLength, count: 5)
        for deterministic in [true, false] {
            let attached = try await agent.evaluate(episodes: 5, deterministic: deterministic)
            let separate = try await agent.evaluate(
                on: environment, episodes: 5, deterministic: deterministic)
            #expect(attached.episodeLengths == lengths)
            #expect(separate.episodeLengths == lengths)
        }
    }

    @Test
    func masksCanBeTurnedOff() async throws {
        for path in Path.allCases {
            let agent = try PPO(
                env: adapter(), config: PPOConfig(nSteps: 16, usesActionMasks: false), seed: 1)
            await #expect(throws: GymnazoError.self, "\(path)") {
                try await train(agent, on: path, timesteps: 192)
            }
        }
    }

    @Test
    func actFollowsTheMaskItIsGiven() async throws {
        let agent = try PPO(
            observationSpace: Box(low: 0, high: 1, shape: [2]), actionSpace: Discrete(n: 4), seed: 1
        )
        let best = try await agent.act(observation: [0, 1])
        var mask = [true, true, true, true]
        #expect(try await agent.act(observation: [0, 1], actionMask: mask) == best)
        guard case .discrete(let bestAction) = best else {
            Issue.record("expected a discrete action, got \(best)")
            return
        }
        mask[bestAction] = false
        #expect(try await agent.act(observation: [0, 1], actionMask: mask) != best)

        let observation = try TensorValue<Float>([0, 1], shape: [2])
        for action in 0..<4 {
            let only = (0..<4).map { $0 == action }
            for deterministic in [true, false] {
                let single = try await agent.act(
                    observation: [0, 1], actionMask: only, deterministic: deterministic)
                #expect(single == .discrete(action))
                let batch = try await agent.act(
                    observations: [observation, observation], actionMasks: [only, nil],
                    deterministic: deterministic)
                #expect(batch[0] == .discrete(action))
                if deterministic { #expect(batch[1] == best) }
            }
        }

        for mask in [[true], [false, false, false, false]] {
            await #expect(throws: GymnazoError.self) {
                try await agent.act(observation: [0, 1], actionMask: mask)
            }
            await #expect(throws: GymnazoError.self) {
                try await agent.act(observations: [observation], actionMasks: [mask])
            }
        }
        await #expect(throws: GymnazoError.self) {
            try await agent.act(observations: [observation], actionMasks: [nil, nil])
        }
    }

    // MARK: Learning

    /// Nothing has changed at the first minibatch, so any difference between the old and new log
    /// probabilities means that the update used another mask than the rollout.
    @Test(arguments: Path.allCases)
    func updatesUseTheMaskOfEachStep(path: Path) async throws {
        let agent = try PPO(
            env: adapter(), config: PPOConfig(nSteps: 16, batchSize: 48, nEpochs: 1), seed: 3)
        let steps = path == .attached ? 16 : 48
        let recorder = MetricRecorder()
        try await train(
            agent, on: path, timesteps: steps,
            callbacks: LearnCallbacks(onTrain: { await recorder.record($0) }))

        let metrics = try #require(await recorder.metrics)
        let approxKL = try #require(metrics[LogKey.Train.approxKL])
        #expect(abs(approxKL) < 1e-5)
        #expect(metrics[LogKey.Train.clipFraction] == 0)
        // Two of the four actions are allowed, and a new policy finds them about equally good.
        let entropyLoss = try #require(metrics[LogKey.Train.entropyLoss])
        #expect(abs(entropyLoss + log(2)) < 0.01)
    }

    @Test
    func forbiddenActionsHaveNoProbabilityAndNoGradient() throws {
        let logits = MLXArray([1, 5, 2, -1] as [Float], [1, 4])
        let mask = MLXArray([true, false, true, false], [1, 4])
        let allowed = [exp(1.0), exp(2.0)].map { $0 / (exp(1.0) + exp(2.0)) }
        let distribution = CategoricalDistribution(actionDim: 4)
            .probaDistribution(actionLogits: logits, actionMask: mask)

        #expect(distribution.mode().item(Int.self) == 2)
        let logProbs = (0..<4).map {
            Double(distribution.logProb(MLXArray([Int32($0)])).item(Float.self))
        }
        #expect(abs(logProbs[0] - log(allowed[0])) < 1e-5)
        #expect(abs(logProbs[2] - log(allowed[1])) < 1e-5)
        #expect(exp(logProbs[1]) == 0)
        #expect(exp(logProbs[3]) == 0)
        let entropy = try #require(distribution.entropy()).item(Float.self)
        #expect(abs(Double(entropy) + allowed.map { $0 * log($0) }.reduce(0, +)) < 1e-5)

        let gradient = grad { (logits: MLXArray) -> MLXArray in
            let distribution = CategoricalDistribution(actionDim: 4)
                .probaDistribution(actionLogits: logits, actionMask: mask)
            return distribution.logProb(MLXArray([Int32(0)])).sum()
                + distribution.entropy()!.sum()
        }
        let values = gradient(logits).asArray(Float.self)
        #expect(values.allSatisfy { $0.isFinite })
        #expect(values[0] != 0)
        #expect(values[2] != 0)
        #expect(values[1] == 0)
        #expect(values[3] == 0)
    }

    /// Random allowed actions earn 10.3 per episode on average, and the best ones 16.
    @Test
    func trainingWithMasksLearns() async throws {
        let agent = try PPO(
            env: adapter(), learningRate: ConstantLearningRate(3e-3),
            config: PPOConfig(nSteps: 64, batchSize: 64, nEpochs: 4), seed: 5)
        try await train(agent, on: .typed, timesteps: 4_000)
        let result = try await agent.evaluate(episodes: 1)
        #expect(result.meanReward > 14)
    }

    // MARK: Spaces and settings

    @Test
    func aMaskOnAnotherActionSpaceThrows() async throws {
        for usesActionMasks in [true, false] {
            let agent = try PPO(
                env: MaskedPairEnvironment(),
                config: PPOConfig(nSteps: 8, batchSize: 8, usesActionMasks: usesActionMasks),
                seed: 1)
            if usesActionMasks {
                await #expect(throws: GymnazoError.self) {
                    try await agent.learn(totalTimesteps: 8, callbacks: nil as LearnCallbacks?)
                }
                await #expect(throws: GymnazoError.self) {
                    try await agent.learn(copies: 2, totalTimesteps: 8) { MaskedPairEnvironment() }
                }
                await #expect(throws: GymnazoError.self) {
                    try await agent.evaluate(episodes: 1)
                }
            } else {
                try await agent.learn(totalTimesteps: 8, callbacks: nil as LearnCallbacks?)
                try await agent.learn(copies: 2, totalTimesteps: 8) { MaskedPairEnvironment() }
                #expect(try await agent.evaluate(episodes: 1).episodeLengths == [4])
            }
            await #expect(throws: GymnazoError.self) {
                try await agent.act(observation: [0], actionMask: [true, true])
            }
        }
    }

    @Test
    func olderSettingsStillLoad() throws {
        let config = PPOConfig(
            nSteps: 1, batchSize: 2, nEpochs: 3, gamma: 0.4, gaeLambda: 0.5, clipRange: 0.6,
            clipRangeVf: 0.7, normalizeAdvantage: false, entCoef: 0.8, vfCoef: 0.9,
            maxGradNorm: 1.1, targetKL: 1.2, useSDE: true, sdeSampleFreq: 4,
            usesActionMasks: false)
        let data = try JSONEncoder().encode(config)
        #expect(try JSONDecoder().decode(PPOConfig.self, from: data) == config)

        var settings = try #require(
            try JSONSerialization.jsonObject(with: data) as? [String: Any])
        for key in ["usesActionMasks", "clipRangeVf", "targetKL"] { settings[key] = nil }
        let older = try JSONDecoder().decode(
            PPOConfig.self, from: JSONSerialization.data(withJSONObject: settings))
        #expect(older.usesActionMasks)
        #expect(older.clipRangeVf == nil)
        #expect(older.targetKL == nil)
        #expect(older.sdeSampleFreq == 4)
    }
}

private actor MetricRecorder {
    private(set) var metrics: [String: Double]?

    func record(_ metrics: [String: Double]) { self.metrics = metrics }
}

/// Reports a mask although its actions are pairs.
private struct MaskedPairEnvironment: Env {
    let observationSpace: any Space = Box(low: 0, high: 1, shape: [1])
    let actionSpace: any Space = MultiDiscrete([2, 2])
    var spec: EnvSpec?
    var renderMode: RenderMode?
    private var steps = 0
    private let info: Info = [EnvInfoKey.actionMask: [true, true]]

    mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        steps = 0
        return Reset(obs: MLXArray([Float(0)]), info: info)
    }

    mutating func step(_ action: MLXArray) throws -> Step {
        steps += 1
        return Step(
            obs: MLXArray([Float(0)]), reward: 0, terminated: steps == 4, truncated: false,
            info: info)
    }

    func render() throws -> RenderOutput? { nil }
    mutating func close() {}
}
