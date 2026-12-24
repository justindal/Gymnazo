import Foundation
import MLX
import Testing

@testable import Gymnazo

/// An environment whose image pixels identify the step, row and column.
private struct NumberedFrameEnvironment: Env {
    let observationSpace: any Space = Box(low: 0, high: 255, shape: [2, 3], dtype: .uint8)
    let actionSpace: any Space = Discrete(n: 2)
    var spec: EnvSpec?
    var renderMode: RenderMode?
    private var stepCount = 0

    private var frame: MLXArray {
        MLXArray((1...6).map { UInt8(10 * stepCount + $0) }, [2, 3])
    }

    mutating func reset(seed _: UInt64?, options _: EnvOptions?) throws -> Reset {
        stepCount = 0
        return Reset(obs: frame)
    }

    mutating func step(_: MLXArray) throws -> Step {
        stepCount += 1
        return Step(obs: frame, reward: 0, terminated: false, truncated: false)
    }
}

private struct BlankImageEnvironment: Env {
    let observationSpace: any Space = Box(low: 0, high: 255, shape: [36, 36, 4], dtype: .uint8)
    let actionSpace: any Space = Box(low: -1, high: 1, shape: [1])
    var spec: EnvSpec?
    var renderMode: RenderMode?

    mutating func reset(seed _: UInt64?, options _: EnvOptions?) throws -> Reset {
        Reset(obs: MLX.zeros([36, 36, 4]).asType(.uint8))
    }

    mutating func step(_: MLXArray) throws -> Step {
        Step(
            obs: MLX.zeros([36, 36, 4]).asType(.uint8),
            reward: 0,
            terminated: false,
            truncated: false
        )
    }
}

@Suite("Algorithm regressions", .serialized)
struct AlgorithmRegressionTests {
    private struct Transition {
        let obs: MLXArray
        let nextObs: MLXArray
    }

    private func pixels(_ array: MLXArray) -> [UInt8] {
        array.reshaped([-1]).asArray(UInt8.self)
    }

    private func stackedTransitions(axis: Int, padding: FrameStackPadding) throws -> [Transition] {
        var environment = try NumberedFrameEnvironment().frameStacked(
            4, paddingType: padding, stackAxis: axis)
        var obs = try environment.reset(seed: nil, options: nil).obs
        return try (0..<6).map { _ in
            let nextObs = try environment.step(MLXArray(Int32(0))).obs
            defer { obs = nextObs }
            return Transition(obs: obs, nextObs: nextObs)
        }
    }

    private func buffer(
        for transitions: [Transition], axis: Int,
        padding: ReplayBuffer.Configuration.FrameStackPadding, optimizeMemoryUsage: Bool
    ) throws -> ReplayBuffer {
        try ReplayBuffer(
            observationSpace: Box(
                low: 0, high: 255, shape: transitions[0].obs.shape, dtype: .uint8),
            actionSpace: Discrete(n: 2),
            config: .init(
                bufferSize: 16, optimizeMemoryUsage: optimizeMemoryUsage,
                handleTimeoutTermination: false,
                frameStack: .init(size: 4, padding: padding, axis: axis), seed: 1))
    }

    /// Rewards hold the index of the transition, so samples can be matched to what was added.
    private func expectSamplesMatch(_ transitions: [Transition], in buffer: ReplayBuffer) throws {
        var buffer = buffer
        for _ in 0..<8 {
            let sample = try buffer.sample(transitions.count)
            #expect(sample.obs.dtype == .uint8)
            #expect(sample.nextObs.dtype == .uint8)
            for (row, reward) in sample.rewards.asArray(Float.self).enumerated() {
                let transition = transitions[Int(reward)]
                #expect(pixels(sample.obs[row]) == pixels(transition.obs))
                #expect(pixels(sample.nextObs[row]) == pixels(transition.nextObs))
            }
        }
    }

    @Test(arguments: [0, 1, -1], [false, true])
    func replayRebuildsStacksWithResetPadding(axis: Int, optimizeMemoryUsage: Bool) throws {
        try checkReplay(
            axis: axis, wrapperPadding: .reset, padding: .reset,
            optimizeMemoryUsage: optimizeMemoryUsage)
    }

    @Test(arguments: [0, 1, -1], [false, true])
    func replayRebuildsStacksWithZeroPadding(axis: Int, optimizeMemoryUsage: Bool) throws {
        try checkReplay(
            axis: axis, wrapperPadding: .zero, padding: .zero,
            optimizeMemoryUsage: optimizeMemoryUsage)
    }

    private func checkReplay(
        axis: Int, wrapperPadding: FrameStackPadding,
        padding: ReplayBuffer.Configuration.FrameStackPadding, optimizeMemoryUsage: Bool
    ) throws {
        let transitions = try stackedTransitions(axis: axis, padding: wrapperPadding)
        var single = try buffer(
            for: transitions, axis: axis, padding: padding,
            optimizeMemoryUsage: optimizeMemoryUsage)
        var batched = single
        for (index, transition) in transitions.enumerated() {
            try single.add(
                obs: transition.obs, action: MLXArray(Int32(0)),
                reward: MLXArray(Float(index)), nextObs: transition.nextObs,
                terminated: false, truncated: false)
            try batched.addBatch(
                obs: transition.obs.expandedDimensions(axis: 0),
                actions: MLXArray([Int32(0)], [1, 1]),
                rewards: MLXArray([Float(index)]),
                nextObs: transition.nextObs.expandedDimensions(axis: 0),
                terminations: [false], truncations: [false])
        }
        try expectSamplesMatch(transitions, in: single)
        try expectSamplesMatch(transitions, in: batched)
    }

    @Test
    func gSDEEntropyCountsEveryActionWithoutFullStd() throws {
        let mean = MLX.zeros([1, 3])
        let latent = MLXArray([0.5, 1.0] as [Float], [1, 2])
        let full = StateDependentNoiseDistribution(
            actionDim: 3, fullStd: true, latentSDEDim: 2)
        full.probaDistribution(
            meanActions: mean, logStd: MLX.zeros([2, 3]) - 0.5, latentSDE: latent)
        let shared = StateDependentNoiseDistribution(
            actionDim: 3, fullStd: false, latentSDEDim: 2)
        shared.probaDistribution(
            meanActions: mean, logStd: MLX.zeros([2, 1]) - 0.5, latentSDE: latent)

        // Both describe the same Gaussian.
        let expected = try #require(full.entropy()).item(Float.self)
        let actual = try #require(shared.entropy()).item(Float.self)
        #expect(abs(expected - actual) < 1e-4)
    }

    @Test
    func warmupJoinsItsBaseSchedule() {
        let schedule = WarmupSchedule(
            baseSchedule: LinearSchedule(initialValue: 1e-3, finalValue: 0),
            warmupFraction: 0.2)
        #expect(abs(schedule.value(at: 0.9) - 0.5e-3) < 1e-9)
        #expect(abs(schedule.value(at: 0.8 + 1e-9) - 1e-3) < 1e-9)
        #expect(abs(schedule.value(at: 0.8 - 1e-9) - 1e-3) < 1e-9)
        #expect(abs(schedule.value(at: 0)) < 1e-9)
    }

    @Test
    func warmupMayLastTheWholeRun() {
        let schedule = WarmupSchedule(
            baseSchedule: LinearSchedule(initialValue: 1e-3, finalValue: 0), warmupFraction: 1)
        #expect(schedule.value(at: 0) == 1e-3)
    }

    @Test
    func ppoBatchSizeMayExceedStepsPerEnvironment() {
        #expect(PPOConfig(nSteps: 128, batchSize: 256).batchSize == 256)
    }

    private func ppoWeights(
        epochs: Int, targetKL: Double?, maxGradNorm: Double = 0
    ) async throws -> [Float] {
        let model = try PPO(
            env: SeededDiscreteTrainingEnvironment(),
            learningRate: ConstantLearningRate(1e-1),
            config: PPOConfig(
                nSteps: 8, batchSize: 8, nEpochs: epochs, maxGradNorm: maxGradNorm,
                targetKL: targetKL),
            seed: 3)
        try await model.learn(totalTimesteps: 8, callbacks: nil)
        return await model.policyParameterValues()
    }

    private func largestDifference(_ lhs: [Float], _ rhs: [Float]) -> Float {
        zip(lhs, rhs).map { abs($0 - $1) }.max() ?? .infinity
    }

    @Test
    func ppoSkipsTheUpdateThatExceedsTargetKL() async throws {
        // There is one batch per epoch. The first update sees no KL, the second is over the limit.
        let oneUpdate = try await ppoWeights(epochs: 1, targetKL: nil)
        let twoUpdates = try await ppoWeights(epochs: 2, targetKL: nil)
        let stopped = try await ppoWeights(epochs: 10, targetKL: 1e-3)
        #expect(largestDifference(oneUpdate, twoUpdates) > 1e-2)
        #expect(largestDifference(stopped, oneUpdate) < 1e-5)
    }

    @Test(arguments: [0, 0.5])
    func ppoTargetKLThatIsNeverReachedChangesNothing(maxGradNorm: Double) async throws {
        let unlimited = try await ppoWeights(epochs: 3, targetKL: nil, maxGradNorm: maxGradNorm)
        let limited = try await ppoWeights(epochs: 3, targetKL: 1e6, maxGradNorm: maxGradNorm)
        #expect(largestDifference(unlimited, limited) < 1e-4)
    }

    @Test
    func normalizeImagesDecidesWhetherPixelsAreDivided() throws {
        func policy(normalizeImages: Bool) throws -> PPOPolicy {
            try PPOPolicy(
                observationSpace: Box(low: 0, high: 255, shape: [36, 36, 1], dtype: .uint8),
                actionSpace: Discrete(n: 2), normalizeImages: normalizeImages,
                initializationKey: MLX.key(1))
        }
        let image = (MLX.ones([1, 36, 36, 1]) * 200).asType(.uint8)
        let divided = image.asType(.float32) / 255
        let on = try policy(normalizeImages: true)
        let off = try policy(normalizeImages: false)
        let expected = on.predictValues(obs: image).item(Float.self)
        #expect(abs(off.predictValues(obs: divided).item(Float.self) - expected) < 1e-5)
        #expect(abs(off.predictValues(obs: image).item(Float.self) - expected) > 1e-3)
    }

    @Test
    func td3CompressesFrameStacksAndLoadsWithItsOwnConfig() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = OffPolicyConfig(
            bufferSize: 16, learningStarts: 0, batchSize: 2,
            replayFrameStack: .init(size: 4, axis: -1), sdeSupported: false)
        let policy = TD3PolicyConfig(
            netArch: .shared([8]), featuresExtractor: .natureCNN(featuresDim: 8))
        let model = try TD3(env: BlankImageEnvironment(), policyConfig: policy, config: config)
        try await model.learn(totalTimesteps: 4, callbacks: nil)
        #expect(await model.storedObservationShape() == [36, 36])

        try await model.save(to: directory)
        let loaded = try await TD3.load(
            from: directory, env: BlankImageEnvironment(), config: config)
        #expect(await loaded.storedObservationShape() == [36, 36])
    }

    @Test
    func ppoPolicyPredictMatchesForward() throws {
        let policy = try PPOPolicy(
            observationSpace: Discrete(n: 4), actionSpace: Box(low: -10, high: 10, shape: [1]),
            initializationKey: MLX.key(1))
        let obs = MLXArray([Int32(2)])
        let expected = policy.forward(obs: obs, deterministic: true).actions
        let predicted = policy.predict(observation: obs, deterministic: true)
        #expect(predicted.shape == expected.shape)
        #expect(predicted.asArray(Float.self) == expected.asArray(Float.self))

        let erased: any Policy = policy
        let viaProtocol = erased.predict(observation: obs, deterministic: true)
        #expect(viaProtocol.shape == expected.shape)
    }

    @Test
    func squashingPoliciesRejectInfiniteActionBounds() {
        #expect(throws: GymnazoError.self) {
            _ = try SAC(
                observationSpace: Box(low: -1, high: 1, shape: [3]),
                actionSpace: Box(low: -1, high: .infinity, shape: [1]))
        }
        #expect(throws: GymnazoError.self) {
            _ = try TD3(
                observationSpace: Box(low: -1, high: 1, shape: [3]),
                actionSpace: Box(low: -1, high: .infinity, shape: [1]))
        }
    }
}

extension TD3 {
    fileprivate func storedObservationShape() -> [Int]? {
        buffer?.storageObsShape
    }
}
