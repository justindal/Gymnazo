import MLX
import Synchronization
import Testing

@testable import Gymnazo

/// Observes the number of steps since the last reset and ends each episode after `length` steps.
private struct CountingValueEnvironment: ValueEnvironment {
    let valueObservationSpace: BoxValueSpace
    let valueActionSpace: DiscreteValueSpace
    let length: Int
    let truncates: Bool
    private var steps = 0

    init(length: Int, truncates: Bool = false) throws {
        valueObservationSpace = try BoxValueSpace(low: 0, high: 100, shape: [1])
        valueActionSpace = try DiscreteValueSpace(n: 2)
        self.length = length
        self.truncates = truncates
    }

    mutating func resetValue(
        seed _: UInt64?, options _: ValueResetOptions?
    ) throws -> ValueReset<TensorValue<Float>> {
        steps = 0
        return ValueReset(observation: try TensorValue([0], shape: [1]))
    }

    mutating func stepValue(_: Int) throws -> ValueStep<TensorValue<Float>> {
        steps += 1
        let ended = steps == length
        return ValueStep(
            observation: try TensorValue([Float(steps)], shape: [1]), reward: 1,
            terminated: ended && !truncates, truncated: ended && truncates)
    }

    mutating func close() {}
}

/// Shows random whole pixels, divided by `divisor`, and records the actions it gets.
private struct PixelValueEnvironment: ValueEnvironment {
    let valueObservationSpace: BoxValueSpace
    let valueActionSpace: DiscreteValueSpace
    let divisor: Float
    let record: @Sendable (TensorValue<Float>, Int) -> Void
    private var generator = SeededGenerator(seed: 3)
    private var pixels: TensorValue<Float>

    init(
        divisor: Float = 1,
        record: @escaping @Sendable (TensorValue<Float>, Int) -> Void = { _, _ in }
    ) throws {
        valueObservationSpace = try BoxValueSpace(low: 0, high: 255, shape: [4, 4, 1])
        valueActionSpace = try DiscreteValueSpace(n: 8)
        self.divisor = divisor
        self.record = record
        pixels = try TensorValue([Float](repeating: 0, count: 16), shape: [4, 4, 1])
        try draw()
    }

    private mutating func draw() throws {
        let values = (0..<16).map { _ in
            Float(UInt8.random(in: 0...255, using: &generator)) / divisor
        }
        pixels = try TensorValue(values, shape: [4, 4, 1])
    }

    mutating func resetValue(
        seed _: UInt64?, options _: ValueResetOptions?
    ) throws -> ValueReset<TensorValue<Float>> {
        ValueReset(observation: pixels)
    }

    mutating func stepValue(_ action: Int) throws -> ValueStep<TensorValue<Float>> {
        record(pixels, action)
        try draw()
        return ValueStep(observation: pixels, reward: Double(action), terminated: false, truncated: false)
    }

    mutating func close() {}
}

extension DQN {
    fileprivate func storedObservations() -> (current: [Float], next: [Float]) {
        (buffer?.observations.asArray(Float.self) ?? [],
            buffer?.nextObservations?.asArray(Float.self) ?? [])
    }
}

@Suite("Batched training", .serialized)
struct ValueTrainingTests {
    @Test
    @MainActor
    func dqnTrainsOnTypedPixels() async throws {
        let agent = try DQN(
            observationSpace: Box(low: 0, high: 255, shape: [4, 4, 1], dtype: .uint8),
            actionSpace: Discrete(n: 8),
            policyConfig: DQNPolicyConfig(netArch: [16], featuresExtractor: .flatten),
            config: DQNConfig(
                bufferSize: 100, learningStarts: 100, explorationInitialEps: 0,
                explorationFinalEps: 0), seed: 4)
        let steps = Mutex<[(TensorValue<Float>, Int)]>([])
        let environment = try PixelValueEnvironment { pixels, action in
            steps.withLock { $0.append((pixels, action)) }
        }
        try await agent.learn(environments: [environment], totalTimesteps: 50)

        let recorded = steps.withLock { $0 }
        #expect(recorded.count == 50)
        for (pixels, action) in recorded {
            #expect(try await agent.act(observation: pixels) == .discrete(action))
        }
    }

    @Test
    @MainActor
    func ppoScalesTypedPixels() async throws {
        func parameters(dtype: DType, divisor: Float) async throws -> [Float] {
            let agent = try PPO(
                observationSpace: Box(low: 0, high: 255 / divisor, shape: [4, 4, 1], dtype: dtype),
                actionSpace: Discrete(n: 8),
                policyConfig: PPOPolicyConfig(netArch: .shared([16]), featuresExtractor: .flatten),
                config: PPOConfig(nSteps: 16, batchSize: 8, nEpochs: 1), seed: 4)
            try await agent.learn(
                environments: [try PixelValueEnvironment(divisor: divisor)], totalTimesteps: 32)
            return await agent.policyParameterValues()
        }
        let pixels = try await parameters(dtype: .uint8, divisor: 1)
        let scaled = try await parameters(dtype: .float32, divisor: 255)
        #expect(pixels.count == scaled.count)
        #expect(zip(pixels, scaled).allSatisfy { abs($0 - $1) < 1e-4 })
    }

    @Test
    @MainActor
    func vectorTrainingStoresObservationsAcrossEpisodeEnds() async throws {
        let model = try DQN(
            observationSpace: Box(low: 0, high: 100, shape: [1]), actionSpace: Discrete(n: 2),
            policyConfig: DQNPolicyConfig(netArch: [8], featuresExtractor: .flatten),
            config: DQNConfig(bufferSize: 10, learningStarts: 10, batchSize: 1), seed: 43
        )
        try await model.learn(
            environments: [
                try CountingValueEnvironment(length: 2), try CountingValueEnvironment(length: 4),
            ], totalTimesteps: 10
        )

        // Each pair holds one frame of both environments.
        let stored = await model.storedObservations()
        #expect(stored.current == [0, 0, 1, 1, 0, 2, 1, 3, 0, 0])
        #expect(stored.next == [1, 1, 2, 2, 1, 3, 2, 4, 1, 1])
    }

    @Test
    @MainActor
    func ppoTrainsAcrossVectorTruncations() async throws {
        let model = try PPO(
            observationSpace: Box(low: 0, high: 100, shape: [1]), actionSpace: Discrete(n: 2),
            policyConfig: PPOPolicyConfig(netArch: .shared([8]), featuresExtractor: .flatten),
            config: PPOConfig(nSteps: 8, batchSize: 4, nEpochs: 1), seed: 43
        )
        let before = await model.policyParameterValues()
        try await model.learn(
            environments: [
                try CountingValueEnvironment(length: 2, truncates: true),
                try CountingValueEnvironment(length: 3, truncates: false),
            ], totalTimesteps: 32
        )

        let after = await model.policyParameterValues()
        #expect(after != before)
        #expect(after.allSatisfy { $0.isFinite })
    }

    @Test
    @MainActor
    func dqnTrainsAcrossVectorFramesAndCountsTransitions() async throws {
        let model = try DQN(
            observationSpace: Box(low: -100, high: 100, shape: [4]), actionSpace: Discrete(n: 2),
            policyConfig: DQNPolicyConfig(netArch: [16], featuresExtractor: .flatten),
            config: DQNConfig(bufferSize: 32, learningStarts: 0, batchSize: 2), seed: 43
        )
        let before = await model.policyParameterValues()
        try await model.learn(
            environments: [try CartPoleValueEnvironment(), try CartPoleValueEnvironment()],
            totalTimesteps: 11
        )
        #expect(await model.timesteps == 12)
        #expect(await model.policyParameterValues() != before)
    }

    @Test
    @MainActor
    func ppoVectorLearningIsSeededAndUpdatesPolicy() async throws {
        func model() throws -> PPO {
            try PPO(
                observationSpace: Box(low: -100, high: 100, shape: [4]),
                actionSpace: Discrete(n: 2),
                policyConfig: PPOPolicyConfig(netArch: .shared([16]), featuresExtractor: .flatten),
                config: PPOConfig(nSteps: 4, batchSize: 3, nEpochs: 2), seed: 43
            )
        }
        let first = try model()
        let second = try model()
        let before = await first.policyParameterValues()
        try await first.learn(
            environments: [try CartPoleValueEnvironment(), try CartPoleValueEnvironment()],
            totalTimesteps: 16
        )
        try await second.learn(
            environments: [try CartPoleValueEnvironment(), try CartPoleValueEnvironment()],
            totalTimesteps: 16
        )
        #expect(await first.timesteps == 16)
        #expect(await first.updates == 4)
        #expect(await first.policyParameterValues() != before)
        let firstWeights = await first.policyParameterValues()
        let secondWeights = await second.policyParameterValues()
        let maximumDifference = zip(firstWeights, secondWeights).map { abs($0 - $1) }.max() ?? 0
        #expect(
            firstWeights == secondWeights, "Maximum seeded weight difference: \(maximumDifference)")
    }

    @Test
    @MainActor
    func continuousVectorLearningUpdatesSACAndTD3() async throws {
        let config = OffPolicyConfig(bufferSize: 32, learningStarts: 2, batchSize: 2)
        let sac = try SAC(
            observationSpace: Box(low: -10, high: 10, shape: [3]),
            actionSpace: Box(low: -2, high: 2, shape: [1]),
            networksConfig: SACNetworksConfig(
                actor: SACActorConfig(netArch: .shared([16]), featuresExtractor: .flatten),
                critic: SACCriticConfig(netArch: [16], featuresExtractor: .flatten)
            ), config: config, seed: 43
        )
        let td3 = try TD3(
            observationSpace: Box(low: -10, high: 10, shape: [3]),
            actionSpace: Box(low: -2, high: 2, shape: [1]),
            policyConfig: TD3PolicyConfig(netArch: .shared([16]), featuresExtractor: .flatten),
            config: config, seed: 43
        )
        let sacBefore = await sac.criticTargetParameterValues()
        let td3Before = await td3.actorParameterValues()
        try await sac.learn(
            environments: [try PendulumValueEnvironment(), try PendulumValueEnvironment()],
            totalTimesteps: 12
        )
        try await td3.learn(
            environments: [try PendulumValueEnvironment(), try PendulumValueEnvironment()],
            totalTimesteps: 12
        )
        #expect(await sac.criticTargetParameterValues() != sacBefore)
        #expect(await td3.actorParameterValues() != td3Before)
        #expect(await sac.timesteps == 12)
        #expect(await td3.timesteps == 12)
    }
    @Test
    @MainActor
    func vectorTrainingRejectsObservationMismatchBeforeMLXExecution() async throws {
        let model = try DQN(
            observationSpace: Box(low: -100, high: 100, shape: [3]), actionSpace: Discrete(n: 2),
            policyConfig: DQNPolicyConfig(netArch: [16], featuresExtractor: .flatten), seed: 43
        )
        await #expect(throws: GymnazoError.self) {
            try await model.learn(environments: [try CartPoleValueEnvironment()], totalTimesteps: 2)
        }
        #expect(await model.timesteps == 0)
    }

    @Test
    func ornsteinUhlenbeckNoiseResetsOnlyFinishedSlots() {
        let noise = TD3OrnsteinUhlenbeckActionNoise(std: 0, theta: 1, dt: 0.5, initialNoise: 1)
        _ = noise.sample(shape: [2, 1], key: MLX.key(1))
        noise.reset(indices: [true, false])
        let result = noise.sample(shape: [2, 1], key: MLX.key(2)).asArray(Float.self)
        #expect(result == [0.5, 0.25])
    }

    @Test
    @MainActor
    func vectorTrainingHonorsProgressCancellationBeforeUpdating() async throws {
        let model = try DQN(
            observationSpace: Box(low: -100, high: 100, shape: [4]), actionSpace: Discrete(n: 2),
            policyConfig: DQNPolicyConfig(netArch: [16], featuresExtractor: .flatten),
            config: DQNConfig(bufferSize: 32, learningStarts: 0, batchSize: 2), seed: 43
        )
        let before = await model.policyParameterValues()
        try await model.learn(
            environments: [try CartPoleValueEnvironment(), try CartPoleValueEnvironment()],
            totalTimesteps: 20, callbacks: LearnCallbacks(onStep: { _, _, _ in false })
        )
        #expect(await model.timesteps == 2)
        #expect(await model.policyParameterValues() == before)
    }

    @Test
    @MainActor
    func dqnTargetUpdateIntervalCountsVectorTransitions() async throws {
        let model = try DQN(
            observationSpace: Box(low: -100, high: 100, shape: [4]), actionSpace: Discrete(n: 2),
            policyConfig: DQNPolicyConfig(netArch: [16], featuresExtractor: .flatten),
            config: DQNConfig(
                bufferSize: 32, learningStarts: 0, batchSize: 2,
                trainFrequency: .init(frequency: 1), targetUpdateInterval: 8
            ), seed: 43
        )
        let recorder = TargetUpdateRecorder(weights: await model.targetParameterValues())
        try await model.learn(
            environments: [try CartPoleValueEnvironment(), try CartPoleValueEnvironment()],
            totalTimesteps: 20,
            callbacks: LearnCallbacks(onStep: { timestep, _, _ in
                await recorder.record(await model.targetParameterValues(), at: timestep)
                return true
            })
        )
        let updates = await recorder.timesteps
        #expect(updates == [8, 16])
    }
}
