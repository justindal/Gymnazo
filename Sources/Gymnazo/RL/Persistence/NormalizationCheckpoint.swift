//
//  NormalizationCheckpoint.swift
//  Gymnazo
//

import Foundation

/// A wrapper whose running statistics belong in a checkpoint.
protocol NormalizationWrapper {
    var statistics: NormalizationStatistics { get }
    var updateRunningMean: Bool { get set }
    func setStatistics(_ statistics: NormalizationStatistics) throws
}

extension NormalizeObservation: NormalizationWrapper {}
extension NormalizeReward: NormalizationWrapper {}

/// Saves and restores the statistics of the normalization wrappers around an environment.
enum NormalizationCheckpoint {
    private struct Entry: Codable {
        let wrapper: String
        let statistics: NormalizationStatistics
    }

    static func save(_ env: (any Env)?, to directory: URL) throws {
        let url = directory.appendingPathComponent(CheckpointFiles.normalization)
        let entries = env.map { collectEntries(of: $0) } ?? []
        guard !entries.isEmpty else {
            if FileManager.default.fileExists(atPath: url.path) {
                try FileManager.default.removeItem(at: url)
            }
            return
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        try encoder.encode(entries).write(to: url)
    }

    /// Pairs saved entries with wrappers of the same type, from the outside in.
    ///
    /// Entries and wrappers without a counterpart are left alone, so an environment can drop
    /// reward normalization for evaluation.
    static func restore(_ env: any Env, from directory: URL) throws {
        let url = directory.appendingPathComponent(CheckpointFiles.normalization)
        guard FileManager.default.fileExists(atPath: url.path) else { return }
        let decoder = JSONDecoder()
        decoder.nonConformingFloatDecodingStrategy = .convertFromString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        var entries = try decoder.decode([Entry].self, from: Data(contentsOf: url))
        for wrapper in wrappers(of: env) {
            try apply(&entries, to: wrapper)
        }
    }

    /// Runs `body` on an environment that normalizes the way the training environment does.
    ///
    /// Wrappers with a counterpart in `training` take its statistics, and keep them fixed until
    /// `body` returns.
    static func withStatistics<Result>(
        of training: (any Env)?,
        on env: inout any Env,
        _ body: (inout any Env) throws -> Result
    ) throws -> Result {
        guard var updates = try fixStatistics(of: &env, to: training) else {
            return try body(&env)
        }
        defer {
            updateWrappers(of: &env) { $0.updateRunningMean = updates.removeFirst() }
        }
        return try body(&env)
    }

    /// Gives wrappers with a counterpart in `training` its statistics and stops their updates.
    ///
    /// - Returns: Whether each wrapper updated its statistics before, or `nil` when `training` has
    ///   none to copy.
    @discardableResult
    static func fixStatistics(of env: inout any Env, to training: (any Env)?) throws -> [Bool]? {
        var entries = training.map { collectEntries(of: $0) } ?? []
        guard !entries.isEmpty else { return nil }

        var updates: [Bool] = []
        var prepared = env
        try updateWrappers(of: &prepared) { wrapper in
            updates.append(wrapper.updateRunningMean)
            if try apply(&entries, to: wrapper) { wrapper.updateRunningMean = false }
        }
        env = prepared
        return updates
    }

    private static func collectEntries(of env: any Env) -> [Entry] {
        wrappers(of: env).map { Entry(wrapper: name(of: $0), statistics: $0.statistics) }
    }

    private static func wrappers(of env: any Env) -> [any NormalizationWrapper] {
        env.wrapperStack.compactMap { $0 as? any NormalizationWrapper }
    }

    /// Moves the first matching entry into the wrapper. Returns `false` if there is none.
    @discardableResult
    private static func apply(
        _ entries: inout [Entry], to wrapper: any NormalizationWrapper
    ) throws -> Bool {
        guard let index = entries.firstIndex(where: { $0.wrapper == name(of: wrapper) })
        else { return false }
        try wrapper.setStatistics(entries.remove(at: index).statistics)
        return true
    }

    /// Changes every normalization wrapper in place, from the outside in.
    private static func updateWrappers(
        of env: inout any Env, _ body: (inout any NormalizationWrapper) throws -> Void
    ) rethrows {
        if var normalization = env as? any NormalizationWrapper {
            try body(&normalization)
            if let updated = normalization as? any Env { env = updated }
        }
        guard var wrapper = env as? any Wrapper else { return }
        var inner = wrapper.env
        try updateWrappers(of: &inner, body)
        wrapper.env = inner
        env = wrapper
    }

    private static func name(of wrapper: any NormalizationWrapper) -> String {
        String(describing: type(of: wrapper))
    }
}
