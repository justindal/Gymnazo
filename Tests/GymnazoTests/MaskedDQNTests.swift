import Foundation
import MLX
import Testing

@testable import Gymnazo

/// Two states and three actions. Action 2 is only allowed in state 0, and episodes are cut off
/// after one step in state 1.
private struct TwoStateEnvironment: Env {
    let observationSpace: any Space = Box(low: 0, high: 1, shape: [2])
    let actionSpace: any Space = Discrete(n: 3)
    var spec: EnvSpec?
    var renderMode: RenderMode?

    static let startMask = [true, true, true]
    var endMask = [true, false, false]

    private func info(_ mask: [Bool]) -> Info {
        [EnvInfoKey.actionMask: .array(mask.map(InfoValue.bool))]
    }

    mutating func reset(seed _: UInt64?, options _: EnvOptions?) throws -> Reset {
        Reset(obs: MLXArray([1, 0] as [Float]), info: info(Self.startMask))
    }

    mutating func step(_: MLXArray) throws -> Step {
        Step(
            obs: MLXArray([0, 1] as [Float]), reward: 1, terminated: false, truncated: true,
            info: info(endMask))
    }

    func render() throws -> RenderOutput? { nil }
    mutating func close() {}
}

extension DQN {
    fileprivate var storedNextMasks: [Bool]? {
        guard let buffer, let masks = buffer.nextActionMasks else { return nil }
        return masks.prefix(buffer.count).asArray(Bool.self)
    }
}

@Suite("Masked DQN", .serialized)
struct MaskedDQNTests {
    private static let space = [StrictMaskModel.stateCount]

    private func agent(
        env: sending any Env, usesActionMasks: Bool = true, doubleQ: Bool = false, seed: UInt64 = 3
    ) throws -> DQN {
        try DQN(
            env: env,
            learningRate: ConstantLearningRate(0.01),
            policyConfig: DQNPolicyConfig(netArch: [16], featuresExtractor: .flatten),
            config: DQNConfig(
                bufferSize: 128, learningStarts: 8, batchSize: 8,
                trainFrequency: .init(frequency: 2), targetUpdateInterval: 20,
                explorationFraction: 0.5, doubleQ: doubleQ, usesActionMasks: usesActionMasks),
            seed: seed)
    }

    private func temporaryDirectory() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    }

    // MARK: Every path follows the mask

    @Test(arguments: [true, false], [true, false])
    func trainingAndEvaluationNeverTakeAForbiddenAction(
        terminates: Bool, doubleQ: Bool
    ) async throws {
        let agent = try agent(
            env: ValueEnvAdapter(StrictMaskBoxEnvironment(terminates: terminates)),
            doubleQ: doubleQ)
        let evaluation = EvalCallback(
            evalEnv: try ValueEnvAdapter(StrictMaskBoxEnvironment(terminates: terminates)),
            config: EvalCallbackConfig(evalFreq: 50, nEvalEpisodes: 2, verbose: 0))
        try await agent.learn(totalTimesteps: 150, callbacks: [evaluation])
        #expect(await agent.numTimesteps == 150)
        #expect(await agent.gradientSteps > 0)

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

    @Test(arguments: [true, false])
    func trainingOnCopiesNeverTakesAForbiddenAction(terminates: Bool) async throws {
        let makeAgent = {
            try agent(env: ValueEnvAdapter(StrictMaskBoxEnvironment(terminates: terminates)))
        }
        let copies = try (0..<3).map { _ in try StrictMaskBoxEnvironment(terminates: terminates) }

        let typed = try makeAgent()
        try await typed.learn(environments: copies, totalTimesteps: 150)
        let erased = try makeAgent()
        try await erased.learn(
            environments: copies.map { AnyValueEnvironment($0) }, totalTimesteps: 150)
        let made = try makeAgent()
        try await made.learn(copies: 3, totalTimesteps: 150) {
            try ValueEnvAdapter(StrictMaskBoxEnvironment(terminates: terminates))
        }

        let expected = try #require(await typed.storedNextMasks)
        #expect(expected.contains(false))
        #expect(await erased.storedNextMasks == expected)
        #expect(await made.storedNextMasks == expected)
    }

    @Test
    func collectingNeverTakesAForbiddenAction() async throws {
        let agent = try agent(env: ValueEnvAdapter(StrictMaskBoxEnvironment()))
        for deterministic in [true, false] {
            let session = try ValueCollectionSession(environments: [
                try StrictMaskBoxEnvironment(), try StrictMaskBoxEnvironment(terminates: false),
            ])
            let collection = try await agent.collect(
                from: session, steps: 40, deterministic: deterministic)
            #expect(collection.frames.count == 40)
        }
    }

    @Test
    func masksCanBeTurnedOff() async throws {
        let agent = try agent(
            env: ValueEnvAdapter(StrictMaskBoxEnvironment()), usesActionMasks: false)
        await #expect(throws: GymnazoError.self) {
            try await agent.learn(totalTimesteps: 150, callbacks: nil as LearnCallbacks?)
        }
        #expect(await agent.storedNextMasks == nil)
    }

    // MARK: act

    @Test
    func actFollowsTheMaskItIsGiven() async throws {
        let agent = try agent(env: ValueEnvAdapter(StrictMaskBoxEnvironment()))
        let observation: [Float] = [1, 0, 0, 0, 0]
        let typed = try TensorValue(observation, shape: Self.space)
        let array = MLXArray(observation).materialized()

        for allowed in 0..<StrictMaskModel.actionCount {
            let mask = (0..<StrictMaskModel.actionCount).map { $0 == allowed }
            for deterministic in [true, false] {
                let actions = [
                    try await agent.act(
                        observation: observation, actionMask: mask, deterministic: deterministic),
                    try await agent.act(
                        observation: typed, actionMask: mask, deterministic: deterministic),
                ]
                #expect(actions == [.discrete(allowed), .discrete(allowed)])
                let result = try await agent.act(
                    observation: array, actionMask: mask, deterministic: deterministic)
                #expect(result.asArray(Int32.self) == [Int32(allowed)])
            }
        }

        let best = try await agent.act(observation: observation)
        #expect(
            try await agent.act(observation: observation, actionMask: [true, true, true, true])
                == best)
        let batch = try await agent.act(
            observations: [typed, typed, typed],
            actionMasks: [[false, true, false, false], nil, [false, false, false, true]])
        #expect(batch == [.discrete(1), best, .discrete(3)])
    }

    @Test
    func masksThatCannotBeUsedThrow() async throws {
        let agent = try agent(env: ValueEnvAdapter(StrictMaskBoxEnvironment()))
        let observation = try TensorValue([1, 0, 0, 0, 0] as [Float], shape: Self.space)
        for mask in [[true], [false, false, false, false]] {
            await #expect(throws: GymnazoError.self) {
                try await agent.act(observation: observation, actionMask: mask)
            }
            await #expect(throws: GymnazoError.self) {
                try await agent.act(observations: [observation], actionMasks: [mask])
            }
        }
        await #expect(throws: GymnazoError.self) {
            try await agent.act(observations: [observation], actionMasks: [])
        }
    }

    // MARK: Learning target

    @Test
    func targetsIgnoreForbiddenActions() {
        let targetValues: [[Float]] = [[1, 5, 3], [4, 2, 6], [7, 8, 9]]
        let onlineValues: [[Float]] = [[3, 9, 1], [1, 2, 3], [5, 4, 6]]
        let masks = [[true, false, true], [true, true, false], [true, true, true]]
        func array(_ rows: [[Float]]) -> MLXArray { MLXArray(rows.flatMap { $0 }, [3, 3]) }
        func best(_ values: [Float], _ mask: [Bool]) -> Int {
            values.indices.filter { mask[$0] }.max { values[$0] < values[$1] }!
        }

        let mask = actionMaskRows(masks, count: 3)
        let plain = DQNMath.nextQ(targetValues: array(targetValues), actionMasks: mask)
        let double = DQNMath.nextQ(
            targetValues: array(targetValues), onlineValues: array(onlineValues),
            actionMasks: mask)
        #expect(
            plain.asArray(Float.self)
                == (0..<3).map { targetValues[$0][best(targetValues[$0], masks[$0])] })
        #expect(
            double.asArray(Float.self)
                == (0..<3).map { targetValues[$0][best(onlineValues[$0], masks[$0])] })
    }

    /// A time limit ends each episode, so the agent still learns from the state after it. Its mask
    /// has to be stored, not the mask of the new episode.
    @Test(arguments: [false, true])
    func theFinalStatesMaskIsStored(resetsItself: Bool) async throws {
        let environment: any Env =
            resetsItself
            ? AutoReset(env: TwoStateEnvironment(), mode: .sameStep) : TwoStateEnvironment()
        let agent = try agent(env: environment)
        try await agent.learn(totalTimesteps: 12, callbacks: nil as LearnCallbacks?)
        let expected = (0..<12).flatMap { _ in TwoStateEnvironment().endMask }
        #expect(await agent.storedNextMasks == expected)
    }

    /// The masks of the last states only matter for the learning target, so nothing else can make
    /// the weights differ.
    @Test(arguments: [false, true])
    func trainingUsesTheStoredMasks(doubleQ: Bool) async throws {
        func trainedWeights(endMask: [Bool]) async throws -> [Float] {
            let agent = try agent(
                env: TwoStateEnvironment(endMask: endMask), doubleQ: doubleQ)
            try await agent.learn(totalTimesteps: 40, callbacks: nil as LearnCallbacks?)
            return await agent.policyParameterValues()
        }
        var weights: [[Float]] = []
        for allowed in 0..<3 {
            weights.append(try await trainedWeights(endMask: (0..<3).map { $0 == allowed }))
        }
        #expect(Set(weights).count == 3)
        #expect(try await trainedWeights(endMask: [true, false, false]) == weights[0])
    }

    // MARK: Learning

    /// Compares wins on a small board with those of random allowed moves.
    @Test
    func learnsMinesweeper() async throws {
        var board = try MinesweeperValueEnvironment(width: 3, height: 3, mines: 2)
        var randomWins = 0
        for seed: UInt64 in 0..<300 {
            let last = try MinesweeperTests.playAtRandom(&board, seed: seed)
            if last.info["won"] == .bool(true) { randomWins += 1 }
        }

        let agent = try DQN(
            env: ValueEnvAdapter(board),
            learningRate: ConstantLearningRate(1e-3),
            policyConfig: DQNPolicyConfig(netArch: [64], featuresExtractor: .flatten),
            config: DQNConfig(
                bufferSize: 4_000, learningStarts: 200, targetUpdateInterval: 200,
                explorationFraction: 0.5),
            seed: 2)
        try await agent.learn(totalTimesteps: 4_000, callbacks: nil as LearnCallbacks?)
        let result = try await agent.evaluate(
            on: MinesweeperValueEnvironment(width: 3, height: 3, mines: 2), episodes: 300)
        // Only a won game returns 2.
        let agentWins = result.episodeRewards.filter { $0 > 1.5 }.count
        #expect(randomWins > 0)
        #expect(agentWins > 3 * randomWins)
    }

    // MARK: Replay buffer and checkpoints

    @Test
    func replayRowsKeepTheirMasksWhenTheBufferWraps() throws {
        func makeBuffer() throws -> ReplayBuffer {
            try ReplayBuffer(
                observationSpace: Box(low: 0, high: 100, shape: [1]),
                actionSpace: Discrete(n: 2), config: .init(bufferSize: 5, seed: 1))
        }
        // Row i has a mask that depends on i, and every third row has none.
        func mask(_ index: Int) -> [Bool]? {
            index % 3 == 0 ? nil : [index % 2 == 0, true]
        }
        var single = try makeBuffer()
        var batched = try makeBuffer()
        #expect(single.nextActionMasks == nil)
        for range in [0..<3, 3..<4, 4..<13] {
            let values = MLXArray(range.map(Float.init), [range.count, 1])
            for index in range {
                try single.add(
                    obs: MLXArray([Float(index)]), action: MLXArray([Int32(0)]),
                    reward: MLXArray(Float(index)), nextObs: MLXArray([Float(index)]),
                    terminated: false, truncated: false, nextActionMask: mask(index))
            }
            try batched.addBatch(
                obs: values, actions: values * 0, rewards: values.reshaped([-1]), nextObs: values,
                terminations: range.map { _ in false }, truncations: range.map { _ in false },
                nextActionMasks: range.map(mask))
        }
        for var buffer in [single, batched] {
            let sample = try buffer.sample(5)
            let masks = try #require(sample.nextActionMasks).asArray(Bool.self)
            for (row, reward) in sample.rewards.asArray(Float.self).enumerated() {
                let expected = mask(Int(reward)) ?? [true, true]
                #expect(Array(masks[(row * 2)..<(row * 2 + 2)]) == expected)
            }
        }
    }

    @Test
    func checkpointsKeepTheSettingAndTheMasks() async throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let saved = try agent(env: ValueEnvAdapter(StrictMaskBoxEnvironment()))
        try await saved.learn(totalTimesteps: 60, callbacks: nil as LearnCallbacks?)
        try await saved.save(to: directory)

        let loaded = try await DQN.load(
            from: directory, env: ValueEnvAdapter(StrictMaskBoxEnvironment()))
        #expect(loaded.config.usesActionMasks)
        #expect(await loaded.storedNextMasks == saved.storedNextMasks)
        try await loaded.learn(totalTimesteps: 90, callbacks: nil, resetProgress: false)

        let unmasked = try agent(env: TwoStateEnvironment(), usesActionMasks: false)
        try await unmasked.learn(totalTimesteps: 12, callbacks: nil as LearnCallbacks?)
        try await unmasked.save(to: directory)
        let other = try await DQN.load(from: directory, env: TwoStateEnvironment())
        #expect(!other.config.usesActionMasks)
        #expect(await other.storedNextMasks == nil)
    }
}
