//
//  NormalizationCheckpoint.swift
//  Gymnazo
//

import Foundation

/// A wrapper whose running statistics belong in a checkpoint.
protocol NormalizationWrapper {
    var statistics: NormalizationStatistics { get }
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
        let entries = env.map { wrappers(of: $0) }?.map {
            Entry(wrapper: name(of: $0), statistics: $0.statistics)
        }
        guard let entries, !entries.isEmpty else {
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
            guard let index = entries.firstIndex(where: { $0.wrapper == name(of: wrapper) })
            else { continue }
            try wrapper.setStatistics(entries.remove(at: index).statistics)
        }
    }

    private static func wrappers(of env: any Env) -> [any NormalizationWrapper] {
        env.wrapperStack.compactMap { $0 as? any NormalizationWrapper }
    }

    private static func name(of wrapper: any NormalizationWrapper) -> String {
        String(describing: type(of: wrapper))
    }
}
