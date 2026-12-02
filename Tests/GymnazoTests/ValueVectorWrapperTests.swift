import Testing

@testable import Gymnazo

/// One slot whose step count drives observations and rewards.
///
/// Each step returns `observe(step, action)` and a reward equal to the step
/// count, and terminates after `length` steps. The applied action is echoed
/// in the info under `"action"`.
private struct ScriptedSlotEnvironment<Space: ValueFlatteningSpace>: ValueEnvironment {
    typealias Observation = Space.Value
    typealias Action = TensorValue<Float>

    let valueObservationSpace: Space
    let valueActionSpace: BoxValueSpace
    let length: Int
    let observe: @Sendable (Int, Float) throws -> Space.Value
    private var elapsed = 0

    init(
        _ space: Space,
        length: Int,
        observe: @escaping @Sendable (Int, Float) throws -> Space.Value
    ) throws {
        self.valueObservationSpace = space
        self.valueActionSpace = try BoxValueSpace(low: -1, high: 1, shape: [1])
        self.length = length
        self.observe = observe
    }

    mutating func resetValue(
        seed _: UInt64?,
        options _: ValueResetOptions?
    ) throws -> ValueReset<Observation> {
        elapsed = 0
        return ValueReset(observation: try observe(0, 0), info: ["reset": .bool(true)])
    }

    mutating func stepValue(_ action: TensorValue<Float>) throws -> ValueStep<Observation> {
        elapsed += 1
        let value = action.elements[0]
        return ValueStep(
            observation: try observe(elapsed, value),
            reward: Double(elapsed),
            terminated: elapsed >= length,
            truncated: false,
            info: ["action": .double(Double(value))]
        )
    }

    mutating func close() {}
}

private func scriptedVector<Space: ValueFlatteningSpace>(
    _ space: Space,
    lengths: [Int],
    autoresetMode: AutoresetMode,
    observe: @escaping @Sendable (Int, Float) throws -> Space.Value
) throws -> AnyValueVectorEnvironment {
    let environments = try lengths.map { length in
        AnyValueEnvironment(try ScriptedSlotEnvironment(space, length: length, observe: observe))
    }
    return try AnyValueVectorEnvironment(
        environments: environments,
        mode: .sync,
        autoresetMode: autoresetMode
    )
}

/// Box observations `[step, action]` in `[-10, 10]`.
private func boxVector(
    lengths: [Int],
    autoresetMode: AutoresetMode = .sameStep
) throws -> AnyValueVectorEnvironment {
    try scriptedVector(
        try BoxValueSpace(low: -10, high: 10, shape: [2]),
        lengths: lengths,
        autoresetMode: autoresetMode
    ) { step, action in
        try TensorValue([Float(step), action], shape: [2])
    }
}

private func action(_ value: Float) throws -> SpaceValue {
    .floatTensor(try TensorValue([value], shape: [1]))
}

private func actions(_ values: Float...) throws -> [SpaceValue] {
    try values.map(action)
}

private func elements(_ value: SpaceValue?) -> [Float]? {
    guard case .floatTensor(let tensor)? = value else { return nil }
    return tensor.elements
}

private func episode(_ info: ValueInfo?) -> (reward: Double, length: Int, time: Double)? {
    guard case .dictionary(let stats)? = info?[EnvInfoKey.episode],
        case .double(let reward)? = stats["r"],
        case .discrete(let length)? = stats["l"],
        case .double(let time)? = stats["t"]
    else { return nil }
    return (reward, length, time)
}

private func isClose(_ lhs: [Float]?, _ rhs: [Double], tolerance: Double = 1e-4) -> Bool {
    guard let lhs, lhs.count == rhs.count else { return false }
    return zip(lhs, rhs).allSatisfy { abs(Double($0) - $1) <= tolerance }
}

/// Mean and unbiased variance, matching ``RunningMeanStd``.
private func moments(_ values: [Double]) -> (mean: Double, variance: Double) {
    let mean = values.reduce(0, +) / Double(values.count)
    guard values.count > 1 else { return (mean, 1) }
    let squares = values.map { ($0 - mean) * ($0 - mean) }.reduce(0, +)
    return (mean, squares / Double(values.count - 1))
}

@Suite("Value vector wrappers")
struct ValueVectorWrapperTests {
    @Test
    func recordsStatisticsWithSameStepAutoreset() async throws {
        let stats = try boxVector(lengths: [2, 3], autoresetMode: .sameStep)
            .recordingStatistics()
        _ = try await stats.reset(seed: 1)

        var finished: [[Int]] = []
        for _ in 0..<6 {
            let result = try await stats.step(try actions(0, 0))
            finished.append((0..<2).filter { episode(result.infos[$0]) != nil })
            for index in 0..<2 where episode(result.infos[index]) != nil {
                #expect(episode(result.finalInfos[index]) != nil)
                #expect((episode(result.infos[index])?.time ?? -1) >= 0)
            }
        }

        #expect(finished == [[], [0], [1], [0], [], [0, 1]])
        #expect(await stats.returnQueue == [3, 6, 3, 3, 6])
        #expect(await stats.lengthQueue == [2, 3, 2, 2, 3])
        #expect(await stats.timeQueue.count == 5)
        #expect(await stats.episodeCount == 5)
    }

    @Test
    func recordsStatisticsWithNextStepAutoreset() async throws {
        let stats = try boxVector(lengths: [2, 3], autoresetMode: .nextStep)
            .recordingStatistics(bufferLength: 3)
        _ = try await stats.reset(seed: 2)

        var recorded: [Int: [(Double, Int)]] = [:]
        for step in 1...7 {
            let result = try await stats.step(try actions(0, 0))
            for index in 0..<2 {
                if let stats = episode(result.infos[index]) {
                    recorded[step, default: []].append((stats.reward, stats.length))
                }
            }
        }

        #expect(recorded.keys.sorted() == [2, 3, 5, 7])
        #expect(recorded[2]?.first?.0 == 3 && recorded[2]?.first?.1 == 2)
        #expect(recorded[3]?.first?.0 == 6 && recorded[3]?.first?.1 == 3)
        #expect(await stats.returnQueue == [6, 3, 6])
        #expect(await stats.lengthQueue == [3, 2, 3])
        #expect(await stats.episodeCount == 4)
    }

    @Test
    func statisticsRejectExistingStatsKey() async throws {
        let stats = try boxVector(lengths: [1]).recordingStatistics(statsKey: "action")
        _ = try await stats.reset(seed: 3)
        await #expect(throws: GymnazoError.self) {
            try await stats.step(try actions(0))
        }
    }

    @Test
    func normalizedObservationsMatchReferenceMoments() async throws {
        let normalized = try boxVector(lengths: [10, 10]).observationsNormalized()
        #expect(normalized.observationSpace.typedSpace(as: BoxValueSpace.self)?.shape == [2])

        var seen: [[Double]] = [[0, 0], [0, 0]]
        _ = try await normalized.reset(seed: 4)
        let batches: [[Float]] = [[0.5, -0.25], [1.0, 0.0], [-0.75, 0.25]]
        var last: ValueVectorStep<SpaceValue>?
        for (step, batch) in batches.enumerated() {
            last = try await normalized.step(try batch.map(action))
            for value in batch {
                seen.append([Double(step + 1), Double(value)])
            }
        }

        let reference = (0..<2).map { column in moments(seen.map { $0[column] }) }
        let mean = await normalized.mean
        let variance = await normalized.variance
        #expect(await normalized.count == Double(seen.count))
        for column in 0..<2 {
            #expect(abs(mean[column] - reference[column].mean) < 1e-9)
            #expect(abs(variance[column] - reference[column].variance) < 1e-9)
        }

        let expected = batches[2].map { value in
            zip([3.0, Double(value)], reference).map { element, moment in
                (element - moment.mean) / (moment.variance + 1e-8).squareRoot()
            }
        }
        for slot in 0..<2 {
            #expect(isClose(elements(last?.observations[slot]), expected[slot]))
        }

        await normalized.setUpdateRunningMean(false)
        _ = try await normalized.step(try actions(1, 1))
        #expect(await normalized.mean == mean)
    }

    @Test
    func normalizedRewardsMatchReferenceDiscountedReturns() async throws {
        let gamma = 0.9
        let normalized = try boxVector(lengths: [2, 5]).rewardsNormalized(gamma: gamma)
        _ = try await normalized.reset(seed: 5)

        var returns = [0.0, 0.0]
        var history: [Double] = []
        var raw = [0.0, 0.0]
        for _ in 0..<4 {
            let result = try await normalized.step(try actions(0, 0))
            for slot in 0..<2 {
                raw[slot] += 1
                returns[slot] = returns[slot] * gamma + raw[slot]
                history.append(returns[slot])
            }
            let scale = (moments(history).variance + 1e-8).squareRoot()
            for slot in 0..<2 {
                #expect(abs(result.rewards[slot] - raw[slot] / scale) < 1e-9)
                if result.terminations[slot] {
                    returns[slot] = 0
                    raw[slot] = 0
                }
            }
        }
        #expect(await normalized.discountedReturns == returns)
        #expect(abs(await normalized.variance - moments(history).variance) < 1e-9)
    }

    @Test
    func normalizeAndReshapeRejectNonBoxObservations() async throws {
        let vector = try await Gymnazo.makeValueVec("FrozenLake", numEnvs: 1)
        #expect(throws: GymnazoError.self) { try vector.observationsNormalized() }
        #expect(throws: GymnazoError.self) { try vector.observationsReshaped(to: [1]) }
        #expect(throws: GymnazoError.self) { try vector.observationsRescaled(min: 0, max: 1) }
        #expect(throws: GymnazoError.self) { try vector.actionsClipped() }
        try await vector.close()
    }

    @Test
    func clipAndRescaleActionsRespectBaseBounds() async throws {
        let clipped = try boxVector(lengths: [10]).actionsClipped()
        #expect(clipped.actionSpace.containsValue(try action(5)))
        _ = try await clipped.reset(seed: 6)
        #expect(try await clipped.step(try actions(5)).infos[0]["action"] == .double(1))
        #expect(try await clipped.step(try actions(-3)).infos[0]["action"] == .double(-1))
        #expect(try await clipped.step(try actions(0.5)).infos[0]["action"] == .double(0.5))

        let rescaled = try boxVector(lengths: [10]).actionsRescaled(min: 0, max: 10)
        #expect(rescaled.actionSpace.containsValue(try action(10)))
        #expect(!rescaled.actionSpace.containsValue(try action(11)))
        _ = try await rescaled.reset(seed: 7)
        #expect(try await rescaled.step(try actions(10)).infos[0]["action"] == .double(1))
        #expect(try await rescaled.step(try actions(0)).infos[0]["action"] == .double(-1))
        #expect(try await rescaled.step(try actions(5)).infos[0]["action"] == .double(0))
        await #expect(throws: GymnazoError.self) {
            try await rescaled.step(try actions(11))
        }
        #expect(throws: GymnazoError.self) {
            try boxVector(lengths: [1]).actionsRescaled(min: 1, max: 1)
        }
    }

    @Test
    func clipRewardsAndRescaleObservationsRespectBounds() async throws {
        let clipped = try boxVector(lengths: [10]).rewardsClipped(min: 0, max: 1.5)
        _ = try await clipped.reset(seed: 8)
        #expect(try await clipped.step(try actions(0)).rewards == [1])
        #expect(try await clipped.step(try actions(0)).rewards == [1.5])
        #expect(throws: GymnazoError.self) {
            try boxVector(lengths: [1]).rewardsClipped(min: 2, max: 1)
        }

        let rescaled = try boxVector(lengths: [10]).observationsRescaled(min: 0, max: 1)
        let space = rescaled.observationSpace.typedSpace(as: BoxValueSpace.self)
        #expect(space?.low.elements == [0, 0])
        #expect(space?.high.elements == [1, 1])
        let reset = try await rescaled.reset(seed: 9)
        #expect(isClose(elements(reset.observations[0]), [0.5, 0.5]))
        let step = try await rescaled.step(try actions(1))
        #expect(isClose(elements(step.observations[0]), [0.55, 0.55]))
    }

    @Test
    func observationWrappersTransformFinalObservations() async throws {
        for mode in [AutoresetMode.sameStep, .nextStep] {
            let reshaped = try boxVector(lengths: [1], autoresetMode: mode)
                .observationsReshaped(to: [2, 1])
            _ = try await reshaped.reset(seed: 10)
            let step = try await reshaped.step(try actions(0.5))
            #expect(step.finalObservations[0] == .floatTensor(try TensorValue([1, 0.5], shape: [2, 1])))
            guard case .floatTensor(let current) = step.observations[0] else {
                Issue.record("Expected a tensor observation.")
                continue
            }
            #expect(current.shape == [2, 1])
        }

        let normalized = try boxVector(lengths: [1]).observationsNormalized()
        _ = try await normalized.reset(seed: 11)
        let step = try await normalized.step(try actions(0.5))
        let final = elements(step.finalObservations[0])
        #expect(final != nil && final != [1, 0.5])
        #expect(normalized.observationSpace.containsValue(step.finalObservations[0]!))

        let flattened = try boxVector(lengths: [1]).observationsReshaped(to: [1, 2])
            .observationsFlattened()
        _ = try await flattened.reset(seed: 12)
        #expect(try await flattened.step(try actions(-0.5)).finalObservations[0]
            == .floatTensor(try TensorValue([1, -0.5], shape: [2])))
    }

    @Test
    func flattenAndCastDiscreteObservations() async throws {
        let flattened = try await Gymnazo.makeValueVec("FrozenLake", numEnvs: 2)
            .observationsFlattened()
        let space = flattened.observationSpace.typedSpace(as: BoxValueSpace.self)
        #expect(space?.shape == [16])
        #expect(space?.high.elements.allSatisfy { $0 == 1 } == true)
        let reset = try await flattened.reset(seed: 13)
        #expect(elements(reset.observations[0])?.reduce(0, +) == 1)
        #expect(elements(reset.observations[0])?.first == 1)
        try await flattened.close()

        let target = try BoxValueSpace(low: 0, high: 15, shape: [1])
        let cast = try await Gymnazo.makeValueVec("FrozenLake", numEnvs: 1)
            .observationsCasted(to: AnyValueSpace(target)) { value in
                guard case .discrete(let state) = value else {
                    throw GymnazoError.invalidState("Expected a discrete observation.")
                }
                return .floatTensor(try TensorValue([Float(state)], shape: [1]))
            }
        #expect(try await cast.reset(seed: 14).observations == [.floatTensor(try TensorValue([0], shape: [1]))])
        try await cast.close()
    }

    @Test
    func filterDictionaryAndTupleObservations() async throws {
        let position = AnyValueSpace(try BoxValueSpace(low: -1, high: 1, shape: [1]))
        let counter = AnyValueSpace(try DiscreteValueSpace(n: 11))

        let dictionary = try scriptedVector(
            DictionaryValueSpace(["position": position, "step": counter]),
            lengths: [1],
            autoresetMode: .sameStep
        ) { step, action in
            ["position": .floatTensor(try TensorValue([action], shape: [1])), "step": .discrete(step)]
        }
        let byKey = try dictionary.filteringObservation(keys: ["step"])
        #expect(byKey.observationSpace.containsValue(.dictionary(["step": .discrete(3)])))
        #expect(try await byKey.reset(seed: 15).observations == [.dictionary(["step": .discrete(0)])])
        let keyed = try await byKey.step(try actions(0.25))
        #expect(keyed.finalObservations == [.dictionary(["step": .discrete(1)])])
        #expect(throws: GymnazoError.self) { try dictionary.filteringObservation(keys: ["missing"]) }
        #expect(throws: GymnazoError.self) { try dictionary.filteringObservation(indices: [0]) }

        let tuple = try scriptedVector(
            TupleValueSpace([counter, position]),
            lengths: [1],
            autoresetMode: .sameStep
        ) { step, action in
            [.discrete(step), .floatTensor(try TensorValue([action], shape: [1]))]
        }
        let byIndex = try tuple.filteringObservation(indices: [1])
        _ = try await byIndex.reset(seed: 16)
        let indexed = try await byIndex.step(try actions(-0.5))
        #expect(indexed.finalObservations == [.tuple([.floatTensor(try TensorValue([-0.5], shape: [1]))])])
        #expect(throws: GymnazoError.self) { try tuple.filteringObservation(indices: [2]) }
    }

    @Test
    func stackedWrappersComposeAndPropagateClose() async throws {
        let base = try boxVector(lengths: [2, 3], autoresetMode: .nextStep)
        let stacked = try base
            .actionsClipped()
            .rewardsClipped(max: 1.5)
            .recordingStatistics()
            .transformed(transformRewards: { $0.map { $0 * 2 } })
        #expect(stacked.numEnvs == 2)
        #expect(stacked.autoresetMode == .nextStep)

        _ = try await stacked.reset(seed: 17)
        let first = try await stacked.step(try actions(5, -5))
        #expect(first.rewards == [2, 2])
        #expect(first.infos.map { $0["action"] } == [.double(1), .double(-1)])
        let second = try await stacked.step(try actions(0, 0))
        #expect(episode(second.infos[0])?.reward == 2.5)
        #expect(episode(second.infos[0])?.length == 2)

        try await stacked.close()
        await #expect(throws: GymnazoError.self) {
            try await base.reset(seed: nil, options: nil)
        }
    }
}
