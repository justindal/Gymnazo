import Foundation
import MLX
import Testing

@testable import Gymnazo

private final class CloseFlag {
    var closed = false
}

private final class ObservationLog {
    var batches: [MLXArray] = []
}

/// Deterministic env: obs = [t, offset + 10 * episode], fixed reward, terminates after `length`.
private struct CountingEnv: Env {
    let actionSpace: any Space = Box(
        low: MLXArray([0, -4] as [Float]),
        high: MLXArray([1, 4] as [Float])
    )
    let observationSpace: any Space = Box(low: -100, high: 100, shape: [2])
    var spec: EnvSpec?
    var renderMode: RenderMode?

    let length: Int
    let reward: Double
    let offset: Float
    let closeFlag: CloseFlag
    var t = 0
    var episode = 0

    init(length: Int, reward: Double, offset: Float = 0, closeFlag: CloseFlag = CloseFlag()) {
        self.length = length
        self.reward = reward
        self.offset = offset
        self.closeFlag = closeFlag
    }

    private var observation: MLXArray {
        MLXArray([Float(t), offset + 10 * Float(episode)])
    }

    mutating func step(_ action: MLXArray) throws -> Step {
        t += 1
        return Step(
            obs: observation,
            reward: reward,
            terminated: t >= length,
            truncated: false,
            info: ["action": .tensor(action)]
        )
    }

    mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        t = 0
        episode += 1
        return Reset(obs: observation)
    }

    mutating func close() {
        closeFlag.closed = true
    }
}

/// Image env with a fixed `[4, 4, 3]` uint8 observation.
private struct ImageEnv: Env {
    let actionSpace: any Space = Discrete(n: 2)
    let observationSpace: any Space = Box(low: 0, high: 255, shape: [4, 4, 3], dtype: .uint8)
    var spec: EnvSpec?
    var renderMode: RenderMode?
    let image = MLXArray(Array(0..<48).map { UInt8($0 * 5) }).reshaped([4, 4, 3])

    mutating func step(_ action: MLXArray) throws -> Step {
        Step(obs: image, reward: 0, terminated: false, truncated: false)
    }

    mutating func reset(seed: UInt64?, options: EnvOptions?) throws -> Reset {
        Reset(obs: image)
    }
}

@MainActor
private func makeCountingVector(
    _ specs: [(length: Int, reward: Double)],
    autoresetMode: AutoresetMode = .nextStep,
    closeFlag: CloseFlag = CloseFlag()
) throws -> SyncVectorEnv {
    let envs: [any Env] = specs.enumerated().map { index, spec in
        CountingEnv(
            length: spec.length,
            reward: spec.reward,
            offset: Float(index),
            closeFlag: closeFlag
        )
    }
    return try SyncVectorEnv(envs: envs, autoresetMode: autoresetMode)
}

private func zeroActions(_ count: Int) -> [MLXArray] {
    Array(repeating: MLXArray([0, 0] as [Float]), count: count)
}

private func approxEqual(_ a: MLXArray, _ b: MLXArray, tolerance: Float = 1e-4) -> Bool {
    a.shape == b.shape && MLX.abs(a - b).max().item(Float.self) <= tolerance
}

private func unbiasedMoments(_ rows: [[Float]]) -> (mean: [Float], variance: [Float]) {
    let n = Float(rows.count)
    let dims = rows[0].count
    var mean = [Float](repeating: 0, count: dims)
    for row in rows { for d in 0..<dims { mean[d] += row[d] / n } }
    var variance = [Float](repeating: 0, count: dims)
    for row in rows {
        for d in 0..<dims { variance[d] += (row[d] - mean[d]) * (row[d] - mean[d]) / (n - 1) }
    }
    return (mean, variance)
}

@Suite("Vector Wrapper Tests")
@MainActor
struct VectorWrapperTests {
    // MARK: RecordEpisodeStatistics

    @Test
    func recordEpisodeStatisticsNextStepSkipsResetStep() throws {
        let envs = try makeCountingVector([(2, 1.0), (3, 0.5)])
            .recordingEpisodeStatistics()
        _ = try envs.reset(seed: 0)

        var results: [VectorStepResult] = []
        for _ in 0..<5 {
            results.append(try envs.step(zeroActions(2)))
        }

        let episode = try #require(results[1].infos[0]["episode"]?.object)
        #expect(episode["r"]?.double == 2.0)
        #expect(episode["l"]?.int == 2)
        #expect(episode["t"]?.double != nil)
        #expect(results[1].infos[1]["episode"] == nil)
        #expect(results[2].infos[0]["episode"] == nil)

        let slot1Episode = try #require(results[2].infos[1]["episode"]?.object)
        #expect(slot1Episode["r"]?.double == 1.5)
        #expect(slot1Episode["l"]?.int == 3)

        // Slot 0's second episode: reset-only step 3, then steps 4-5. Length 2, not 3.
        let second = try #require(results[4].infos[0]["episode"]?.object)
        #expect(second["l"]?.int == 2)
        #expect(second["r"]?.double == 2.0)

        #expect(envs.episodeCount == 3)
        #expect(envs.lengthQueue == [2, 3, 2])
        #expect(envs.returnQueue == [2.0, 1.5, 2.0])
        #expect(envs.timeQueue.count == 3)
    }

    @Test
    func recordEpisodeStatisticsSameStepAndBuffer() throws {
        let envs = try makeCountingVector([(2, 1.0), (3, 0.5)], autoresetMode: .sameStep)
            .recordingEpisodeStatistics(bufferLength: 2)
        _ = try envs.reset(seed: 0)

        var results: [VectorStepResult] = []
        for _ in 0..<6 {
            results.append(try envs.step(zeroActions(2)))
        }

        // Slot 0 ends on steps 2, 4, 6; slot 1 on steps 3, 6.
        for step in [1, 3, 5] {
            let episode = try #require(results[step].infos[0]["episode"]?.object)
            #expect(episode["l"]?.int == 2)
            #expect(episode["r"]?.double == 2.0)
        }
        for step in [2, 5] {
            let episode = try #require(results[step].infos[1]["episode"]?.object)
            #expect(episode["l"]?.int == 3)
            #expect(episode["r"]?.double == 1.5)
        }
        #expect(envs.episodeCount == 5)
        #expect(envs.lengthQueue == [2, 3])
        #expect(envs.returnQueue == [2.0, 1.5])
    }

    @Test
    func recordEpisodeStatisticsRejectsInvalidBuffer() throws {
        let base = try makeCountingVector([(2, 1.0)])
        #expect(throws: GymnazoError.invalidRecordBufferLength(0)) {
            try base.recordingEpisodeStatistics(bufferLength: 0)
        }
    }

    // MARK: Normalization

    @Test
    func runningMeanStdBatchUpdateMatchesSequential() {
        let rows: [[Float]] = [[1, 2], [3, -1], [0.5, 4], [7, 7], [-2, 0]]
        let sequential = RunningMeanStdMLX(shape: [2])
        rows.forEach { sequential.update(MLXArray($0)) }

        let batched = RunningMeanStdMLX(shape: [2])
        batched.update(batch: MLXArray(rows.prefix(2).flatMap { $0 }).reshaped([2, 2]))
        batched.update(batch: MLXArray(rows.suffix(3).flatMap { $0 }).reshaped([3, 2]))

        #expect(batched.count == sequential.count)
        #expect(approxEqual(batched.mean, sequential.mean))
        #expect(approxEqual(batched.variance, sequential.variance))
    }

    @Test
    func normalizeObservationMatchesReferenceMoments() throws {
        let log = ObservationLog()
        let base = try makeCountingVector([(2, 1.0), (3, 0.5), (4, 0.25)])
        let normalized = try base
            .observationsTransformed { batch in
                // Terminal observations also pass through as batches of one; skip those.
                if batch.dim(0) == 3 { log.batches.append(batch) }
                return batch
            }
            .observationsNormalized()

        _ = try normalized.reset(seed: 0)
        var last = MLXArray(0)
        for _ in 0..<6 {
            last = try normalized.step(zeroActions(3)).observations
        }

        let rows = log.batches.flatMap { batch in
            (0..<batch.dim(0)).map { batch[$0].asArray(Float.self) }
        }
        #expect(rows.count == 21)
        let reference = unbiasedMoments(rows)
        let rms = normalized.runningMeanStd
        #expect(rms.count == 21)
        #expect(approxEqual(rms.mean, MLXArray(reference.mean)))
        #expect(approxEqual(rms.variance, MLXArray(reference.variance), tolerance: 1e-2))

        let raw = try #require(log.batches.last)
        let expected =
            (raw - MLXArray(reference.mean))
            / (MLX.sqrt(MLXArray(reference.variance)) + normalized.epsilon)
        #expect(approxEqual(last, expected, tolerance: 1e-3))

        normalized.updateRunningMean = false
        _ = try normalized.step(zeroActions(3))
        #expect(rms.count == 21)
    }

    @Test
    func normalizeRewardTracksPerSlotDiscountedReturn() throws {
        let gamma: Float = 0.9
        let envs = try makeCountingVector([(2, 1.0), (3, 0.5)])
            .rewardsNormalized(gamma: gamma)
        _ = try envs.reset(seed: 0)

        _ = try envs.step(zeroActions(2))
        _ = try envs.step(zeroActions(2))
        #expect(envs.accumulatedReturns[0] == 0)
        #expect(abs(envs.accumulatedReturns[1] - 0.95) < 1e-6)

        let third = try envs.step(zeroActions(2))
        #expect(envs.accumulatedReturns == [0, 0])

        // Step 3 is slot 0's reset-only step, so it doesn't feed the statistics.
        let returns: [Float] = [1, 0.5, 1.9, 0.95, 1.355]
        let reference = unbiasedMoments(returns.map { [$0] })
        let rms = envs.runningMeanStd
        #expect(rms.count == 5)
        #expect(abs(rms.mean.item(Float.self) - reference.mean[0]) < 1e-5)
        #expect(abs(rms.variance.item(Float.self) - reference.variance[0]) < 1e-5)

        let rewards = third.rewards.asArray(Float.self)
        let expected = 0.5 / (reference.variance[0] + envs.epsilon).squareRoot()
        #expect(rewards[0] == 0)
        #expect(abs(rewards[1] - expected) < 1e-4)
    }

    // MARK: Actions and rewards

    @Test
    func clipActionClampsToBounds() throws {
        let envs = try makeCountingVector([(10, 1.0), (10, 1.0)]).actionsClipped()
        _ = try envs.reset(seed: 0)
        let result = try envs.step([
            MLXArray([5, -5] as [Float]),
            MLXArray([0.5, 1] as [Float]),
        ])
        let first = try #require(result.infos[0]["action"]?.tensor)
        let second = try #require(result.infos[1]["action"]?.tensor)
        #expect(first.asArray(Float.self) == [1, -4])
        #expect(second.asArray(Float.self) == [0.5, 1])
    }

    @Test
    func rescaleActionMapsSourceRangeIntoBounds() throws {
        let envs = try makeCountingVector([(10, 1.0), (10, 1.0), (10, 1.0)]).actionsRescaled()
        let space = try #require(envs.singleActionSpace as? Box)
        #expect(space.low.asArray(Float.self) == [-1, -1])
        #expect(space.high.asArray(Float.self) == [1, 1])
        #expect(envs.actionSpace.shape == [3, 2])

        _ = try envs.reset(seed: 0)
        let result = try envs.step([
            MLXArray([0, 0] as [Float]),
            MLXArray([1, -1] as [Float]),
            MLXArray([3, 0.5] as [Float]),
        ])
        let actions = try result.infos.map { try #require($0["action"]?.tensor) }
        #expect(approxEqual(actions[0], MLXArray([0.5, 0] as [Float])))
        #expect(approxEqual(actions[1], MLXArray([1, -4] as [Float])))
        #expect(approxEqual(actions[2], MLXArray([1, 2] as [Float])))
    }

    @Test
    func clipAndTransformRewards() throws {
        let clipped = try makeCountingVector([(10, 1.0), (10, 0.5), (10, -3.0)])
            .rewardsClipped(min: -1, max: 0.8)
        _ = try clipped.reset(seed: 0)
        #expect(try clipped.step(zeroActions(3)).rewards.asArray(Float.self) == [0.8, 0.5, -1])

        let perSlot = try makeCountingVector([(10, 1.0), (10, 0.5)])
            .eachRewardTransformed { $0 * 2 + 1 }
        _ = try perSlot.reset(seed: 0)
        #expect(try perSlot.step(zeroActions(2)).rewards.asArray(Float.self) == [3, 2])

        let base = try makeCountingVector([(10, 1.0)])
        #expect(throws: GymnazoError.self) { try base.rewardsClipped() }
    }

    // MARK: Observations

    @Test
    func finalObservationsAreTransformed() throws {
        for mode in [AutoresetMode.nextStep, .sameStep] {
            let base = try makeCountingVector([(2, 1.0), (5, 1.0)], autoresetMode: mode)
            let envs = try base
                .observationsTransformed { $0 * 2 }
                .eachObservationTransformed { $0 + 1 }
                .observationsReshaped(to: [1, 2])
            #expect(envs.singleObservationSpace.shape == [1, 2])
            #expect(envs.observationSpace.shape == [2, 1, 2])

            _ = try envs.reset(seed: 0)
            _ = try envs.step(zeroActions(2))
            let done = try envs.step(zeroActions(2))
            #expect(done.observations.shape == [2, 1, 2])

            let final = try #require(done.infos[0]["final_observation"]?.tensor)
            #expect(final.shape == [1, 2])
            // Raw terminal obs is [t: 2, offset 0 + 10 * episode 1], then * 2 + 1.
            #expect(final.asArray(Float.self) == [5, 21])
            #expect(done.infos[1]["final_observation"] == nil)
        }
    }

    @Test
    func normalizedFinalObservationDoesNotUpdateStatistics() throws {
        let envs = try makeCountingVector([(1, 1.0), (1, 1.0)]).observationsNormalized()
        _ = try envs.reset(seed: 0)
        let result = try envs.step(zeroActions(2))
        #expect(envs.runningMeanStd.count == 4)
        let final = try #require(result.infos[0]["final_observation"]?.tensor)
        let rms = envs.runningMeanStd
        let raw = MLXArray([1, 10] as [Float])
        #expect(approxEqual(final, (raw - rms.mean) / (rms.std + envs.epsilon)))
    }

    @Test
    func imageObservationWrappersMatchSingleEnvTransforms() throws {
        let base = try SyncVectorEnv(envs: [ImageEnv(), ImageEnv()])
        let gray = try base.grayscale(keepDim: true).resized(to: (2, 2))
        #expect(gray.singleObservationSpace.shape == [2, 2, 1])
        #expect(gray.observationSpace.shape == [2, 2, 2, 1])

        let batch = try gray.reset(seed: 0).observations
        var single = try ResizeObservation(
            env: try GrayscaleObservation(env: ImageEnv(), keepDim: true),
            shape: (2, 2)
        )
        let expected = try single.reset(seed: 0).obs
        #expect(batch.shape == [2, 2, 2, 1])
        #expect(batch.dtype == expected.dtype)
        #expect(batch[0].asArray(UInt8.self) == expected.asArray(UInt8.self))
        #expect(batch[1].asArray(UInt8.self) == expected.asArray(UInt8.self))

        let flat = try base.observationsFlattened()
        #expect(flat.singleObservationSpace.shape == [48])
        #expect(try flat.reset(seed: 0).observations.shape == [2, 48])
    }

    @Test
    func rescaleAndDtypeObservations() throws {
        let envs = try makeCountingVector([(10, 1.0), (10, 1.0)])
            .observationsRescaled(min: 0, max: 1)
            .observationsCast(to: .float16)
        let space = try #require(envs.singleObservationSpace as? Box)
        #expect(space.dtype == .float16)
        #expect(space.low.asType(.float32).asArray(Float.self) == [0, 0])
        #expect(space.high.asType(.float32).asArray(Float.self) == [1, 1])

        let obs = try envs.reset(seed: 0).observations
        #expect(obs.dtype == .float16)
        // Slot 1 raw obs is [0, 1 + 10]; (x + 100) / 200.
        #expect(approxEqual(obs[1].asType(.float32), MLXArray([0.5, 0.555] as [Float]), tolerance: 1e-3))

        var single = try RescaleObservation(
            env: CountingEnv(length: 10, reward: 1, offset: 1),
            minObs: 0,
            maxObs: 1
        )
        #expect(approxEqual(try single.reset(seed: 0).obs, MLXArray([0.5, 0.555] as [Float])))
    }

    @Test
    func singleEnvReshapeAndDtypeValidation() throws {
        #expect(throws: GymnazoError.self) {
            try ReshapeObservation(env: CountingEnv(length: 1, reward: 0), shape: [3])
        }
        let discrete = try DtypeObservation.transformedSpace(Discrete(n: 4, start: 1), dtype: .float32)
        #expect(discrete.low.item(Float.self) == 1)
        #expect(discrete.high.item(Float.self) == 4)
    }

    // MARK: Stacking

    @Test
    func stackedWrappersForwardAndClosePropagates() throws {
        let flag = CloseFlag()
        let base = try makeCountingVector([(2, 1.0), (3, 1.0)], closeFlag: flag)
        let envs = try base
            .actionsClipped()
            .observationsNormalized()
            .recordingEpisodeStatistics()

        #expect(envs.numEnvs == 2)
        #expect(envs.unwrapped === base)
        #expect(envs.autoresetMode == .nextStep)
        #expect(envs.singleActionSpace is Box)

        _ = try envs.reset(seed: 0)
        let first = try envs.step([MLXArray([9, 9] as [Float]), MLXArray([-9, -9] as [Float])])
        #expect(first.infos[0]["action"]?.tensor?.asArray(Float.self) == [1, 4])
        _ = try envs.step(zeroActions(2))
        #expect(envs.episodeCount == 1)

        #expect(envs.closed == false)
        envs.close()
        #expect(envs.closed)
        #expect(base.closed)
        #expect(flag.closed)
    }
}
