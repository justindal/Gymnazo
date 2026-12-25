import Foundation
import MLX
import Testing

@testable import Gymnazo

@Suite("Action masks", .serialized)
struct ActionMaskTests {
    // MARK: Reading masks

    @Test
    func masksAreReadFromListsAndTensors() throws {
        let expected = [true, false, true]
        let masks: [InfoValue] = [
            [true, false, true], [1, 0, 1], .tensor(MLXArray([true, false, true])),
            .tensor(MLXArray([1, 0, 1] as [Int8])), .sendable([true, false, true]),
        ]
        for mask in masks {
            let info: Info = [EnvInfoKey.actionMask: mask]
            #expect(Reset(obs: MLXArray(0), info: info).actionMask == expected)
            let step = Step(
                obs: MLXArray(0), reward: 0, terminated: false, truncated: false, info: info)
            #expect(step.actionMask == expected)
        }

        for mask: SpaceValue in [
            .multiBinary(expected), .multiDiscrete([1, 0, 1]),
            .boolTensor(try TensorValue(expected, shape: [3])),
            .intTensor(try TensorValue([1, 0, 1], shape: [3])),
        ] {
            let info = [EnvInfoKey.actionMask: mask]
            #expect(ValueReset(observation: 0, info: info).actionMask == expected)
            let step = ValueStep(
                observation: 0, reward: 0, terminated: false, truncated: false, info: info)
            #expect(step.actionMask == expected)
        }
    }

    @Test
    func missingAndMalformedMasksAreNil() {
        #expect(Reset(obs: MLXArray(0)).actionMask == nil)
        #expect(ValueReset(observation: 0).actionMask == nil)
        #expect(Reset(obs: MLXArray(0), info: ["action_mask": "all"]).actionMask == nil)
        #expect(Reset(obs: MLXArray(0), info: ["action_mask": [true, "no"]]).actionMask == nil)
    }

    @Test
    func masksThatCannotBeUsedThrow() async throws {
        for mask: SpaceValue in [
            .text("all"), .multiBinary([true]), .multiBinary([true, true, true]),
            .multiBinary([false, false]),
        ] {
            let agent = try TabularAgent(
                env: ValueEnvAdapter(FixedMaskEnvironment(mask: mask)), updateRule: .qLearning,
                seed: 1)
            await #expect(throws: GymnazoError.self, "\(mask)") {
                try await agent.learn(totalTimesteps: 1, callbacks: nil as LearnCallbacks?)
            }
            await #expect(throws: GymnazoError.self, "\(mask)") {
                try await agent.evaluate(on: FixedMaskEnvironment(mask: mask), episodes: 1)
            }
        }
    }

    // MARK: Tabular agents

    @Test(arguments: [TabularAgent.UpdateRule.qLearning, .sarsa], [true, false])
    func tabularAgentsNeverTakeAForbiddenAction(
        rule: TabularAgent.UpdateRule, terminates: Bool
    ) async throws {
        let agent = try TabularAgent(
            env: ValueEnvAdapter(StrictMaskTableEnvironment(terminates: terminates)),
            updateRule: rule, config: TabularConfig(epsilonDecay: 0.95), seed: 3)
        let evaluation = EvalCallback(
            evalEnv: try ValueEnvAdapter(StrictMaskTableEnvironment(terminates: terminates)),
            config: EvalCallbackConfig(evalFreq: 100, nEvalEpisodes: 2, verbose: 0))
        try await agent.learn(totalTimesteps: 400, callbacks: [evaluation])
        #expect(await agent.numTimesteps == 400)

        let environment = try StrictMaskTableEnvironment(terminates: terminates)
        for deterministic in [true, false] {
            let attached = try await agent.evaluate(episodes: 5, deterministic: deterministic)
            let separate = try await agent.evaluate(
                on: environment, episodes: 5, deterministic: deterministic)
            let lengths = [Int](repeating: StrictMaskModel.episodeLength, count: 5)
            #expect(attached.episodeLengths == lengths)
            #expect(separate.episodeLengths == lengths)
        }
    }

    @Test
    func masksCanBeTurnedOff() async throws {
        let agent = try TabularAgent(
            env: ValueEnvAdapter(StrictMaskTableEnvironment()), updateRule: .qLearning,
            config: TabularConfig(usesActionMasks: false), seed: 1)
        await #expect(throws: GymnazoError.self) {
            try await agent.learn(totalTimesteps: 200, callbacks: nil as LearnCallbacks?)
        }
    }

    /// The best value of state 1 belongs to action 1, which the mask forbids.
    @Test(arguments: [TabularAgent.UpdateRule.qLearning, .sarsa])
    func tabularTargetsIgnoreForbiddenActions(rule: TabularAgent.UpdateRule) async throws {
        for (usesActionMasks, expected) in [(true, Float(1)), (false, 1.75)] {
            let agent = TabularAgent(
                updateRule: rule,
                config: TabularConfig(
                    learningRate: 0.5, gamma: 0.5, epsilon: 0, epsilonDecay: 1, minEpsilon: 0,
                    usesActionMasks: usesActionMasks),
                numStates: 2, numActions: 2, seed: 1,
                qTable: MLXArray([0, 0, 2, 5] as [Float], [2, 2]), timesteps: 0,
                explorationRate: 0)
            try await agent.setEnv(
                ValueEnvAdapter(FixedMaskEnvironment(mask: .multiBinary([true, false]))))
            try await agent.learn(totalTimesteps: 1, callbacks: nil as LearnCallbacks?)
            #expect(await agent.tableValues() == [expected, 0, 2, 5])
        }
    }

    @Test
    func actFollowsTheMaskItIsGiven() async throws {
        let agent = TabularAgent(
            updateRule: .qLearning, config: TabularConfig(epsilon: 1), numStates: 1, numActions: 4,
            seed: 1, qTable: MLXArray([1, 4, 3, 2] as [Float], [1, 4]), timesteps: 0,
            explorationRate: 1)
        let state = SpaceValue.discrete(0)
        #expect(try await agent.act(observation: state) == .discrete(1))
        let mask = [true, false, true, false]
        #expect(try await agent.act(observation: state, actionMask: mask) == .discrete(2))

        var chosen: Set<Int> = []
        for _ in 0..<50 {
            let action = try await agent.act(
                observation: state, actionMask: mask, deterministic: false)
            if case .discrete(let value) = action { chosen.insert(value) }
        }
        #expect(chosen == [0, 2])

        for mask in [[true], [false, false, false, false]] {
            await #expect(throws: GymnazoError.self) {
                try await agent.act(observation: state, actionMask: mask)
            }
        }
    }

    @Test
    func olderTabularSettingsStillLoad() throws {
        let data = try JSONEncoder().encode(TabularConfig(gamma: 0.9, usesActionMasks: false))
        #expect(try JSONDecoder().decode(TabularConfig.self, from: data).usesActionMasks == false)

        var settings = try #require(
            try JSONSerialization.jsonObject(with: data) as? [String: Any])
        settings["usesActionMasks"] = nil
        let older = try JSONDecoder().decode(
            TabularConfig.self, from: JSONSerialization.data(withJSONObject: settings))
        #expect(older.usesActionMasks)
        #expect(older.gamma == 0.9)
    }

    // MARK: Copies

    /// Takes the first allowed action of each copy for one episode and returns the last frame.
    private func playOneEpisode(_ vector: some TrainingVector) async throws -> TrainingFrame {
        var vector = vector
        var masks = try await vector.reset(seed: 1, isolation: nil).actionMasks
        var frame: TrainingFrame?
        for _ in 0..<StrictMaskModel.episodeLength {
            let actions = try masks.map { mask in
                PolicyAction.discrete(try #require(mask?.firstIndex(of: true)))
            }
            let next = try await vector.step(actions, isolation: nil)
            masks = next.actionMasks
            frame = next
        }
        return try #require(frame)
    }

    @Test(arguments: [true, false])
    func copiesKeepTheMasksOfEndedAndNewEpisodesApart(terminates: Bool) async throws {
        let space = Box(low: 0, high: 1, shape: [StrictMaskModel.stateCount])
        let count = StrictMaskModel.actionCount
        let environments = try (0..<2).map { _ in
            try StrictMaskBoxEnvironment(terminates: terminates)
        }
        let frames = [
            try await playOneEpisode(
                TypedTrainingVector(environments, space: space, maskedActionCount: count)),
            try await playOneEpisode(
                ErasedTrainingVector(
                    environments.map { AnyValueEnvironment($0) }, space: space,
                    maskedActionCount: count)),
            try await playOneEpisode(
                EnvTrainingVector(
                    environments.map { try ValueEnvAdapter($0) }, space: space,
                    maskedActionCount: count)),
        ]
        // The first allowed actions lead through the states 1, 3, 0, 1, 3, 0 and 1.
        let last = terminates ? [true, true, true, true] : StrictMaskModel.mask(1)
        for frame in frames {
            #expect(frame.dones == [true, true])
            #expect(frame.nextActionMasks == [last, last])
            #expect(frame.actionMasks == [StrictMaskModel.mask(0), StrictMaskModel.mask(0)])
        }
    }

    @Test
    func copiesReadNoMasksForAgentsThatIgnoreThem() async throws {
        let space = Box(low: 0, high: 1, shape: [StrictMaskModel.stateCount])
        var vector = try TypedTrainingVector([StrictMaskBoxEnvironment()], space: space)
        let start = try await vector.reset(seed: 1, isolation: nil)
        #expect(start.actionMasks == [nil])
        let frame = try await vector.step([.discrete(0)], isolation: nil)
        #expect(frame.actionMasks == [nil])
        #expect(frame.nextActionMasks == [nil])
    }

    // MARK: Environments

    @Test
    func theMaskOf2048AllowsTheMovesThatChangeTheBoard() throws {
        var forbidden = 0
        for seed in 0..<20 {
            var environment = TwentyFortyEight()
            var typed = try TwentyFortyEightValueEnvironment()
            let reset = try environment.reset(seed: UInt64(seed))
            let typedReset = try typed.resetValue(seed: UInt64(seed))
            var mask = try #require(reset.actionMask)
            #expect(typedReset.actionMask == mask)

            for turn in 0..<200 {
                let board = environment.currentSnapshot.tiles
                for action in 0..<4 {
                    var copy = environment
                    _ = try copy.step(MLXArray(Int32(action)))
                    #expect((copy.currentSnapshot.tiles != board) == mask[action])
                }
                forbidden += mask.filter { !$0 }.count
                let allowed = mask.indices.filter { mask[$0] }
                let action = allowed[turn % allowed.count]
                let step = try environment.step(MLXArray(Int32(action)))
                let typedStep = try typed.stepValue(action)
                mask = try #require(step.actionMask)
                #expect(typedStep.actionMask == mask)
                #expect(mask.contains(true) != step.terminated)
                if step.terminated { break }
            }
        }
        #expect(forbidden > 0)
    }

    @Test
    func taxiReportsTheSameMaskInBothForms() async throws {
        let environment = try #require(try await Gymnazo.make("Taxi").unwrapped as? Taxi)
        let typed = try TaxiValueEnvironment()
        for state in 0..<500 {
            let mask = environment.actionMask(for: state).map { $0 == 1 }
            #expect(typed.actionMask(for: state) == mask)
        }
        let reset = try environment.reset(seed: 1)
        #expect(reset.actionMask == typed.actionMask(for: reset.obs.item(Int.self)))
    }

    @Test
    func checkEnvChecksTheMask() throws {
        let valid = try ValueEnvAdapter(FixedMaskEnvironment(mask: .multiBinary([true, false])))
        #expect(!(try Gymnazo.checkEnv(valid)).contains { $0.contains("mask") })

        for mask in [[true], [false, false]] {
            let environment = try ValueEnvAdapter(FixedMaskEnvironment(mask: .multiBinary(mask)))
            #expect(throws: EnvCheckError.self) { try Gymnazo.checkEnv(environment) }
        }
    }
}
