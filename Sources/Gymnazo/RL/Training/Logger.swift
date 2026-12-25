import Foundation

/// Metric names as strings. ``MetricKey`` has them as typed values.
public enum LogKey {
    /// Keys for rollout statistics.
    public enum Rollout {
        /// Mean episode return.
        public static let epRewMean = "rollout/ep_rew_mean"
        /// Standard deviation of episode returns.
        public static let epRewStd = "rollout/ep_rew_std"
        /// Mean episode length.
        public static let epLenMean = "rollout/ep_len_mean"
        /// Fraction of successful episodes.
        public static let successRate = "rollout/success_rate"
    }

    /// Keys for training statistics.
    public enum Train {
        /// Total loss.
        public static let loss = "train/loss"
        /// Policy loss.
        public static let policyLoss = "train/policy_loss"
        /// Value function loss.
        public static let valueLoss = "train/value_loss"
        /// Entropy loss.
        public static let entropyLoss = "train/entropy_loss"
        /// Current learning rate.
        public static let learningRate = "train/learning_rate"
        /// Number of gradient updates.
        public static let nUpdates = "train/n_updates"
        /// Approximate KL divergence between old and new policies.
        public static let approxKL = "train/approx_kl"
        /// Fraction of samples whose policy ratio was clipped.
        public static let clipFraction = "train/clip_fraction"
        /// Entropy coefficient.
        public static let entCoef = "train/ent_coef"
        /// Actor loss.
        public static let actorLoss = "train/actor_loss"
        /// Critic loss.
        public static let criticLoss = "train/critic_loss"
        /// Exploration rate (epsilon).
        public static let explorationRate = "train/exploration_rate"
    }

    /// Keys for evaluation statistics.
    public enum Eval {
        /// Mean evaluation return.
        public static let meanReward = "eval/mean_reward"
        /// Standard deviation of evaluation returns.
        public static let stdReward = "eval/std_reward"
        /// Mean evaluation episode length.
        public static let meanEpLength = "eval/mean_ep_length"
    }

    /// Keys for timing statistics.
    public enum Time {
        /// Timesteps per second.
        public static let fps = "time/fps"
        /// Timesteps taken so far.
        public static let totalTimesteps = "time/total_timesteps"
        /// Seconds since training started.
        public static let timeElapsed = "time/time_elapsed"
        /// Training iterations completed.
        public static let iterations = "time/iterations"
    }
}

/// Output format for logging.
public enum LogFormat: Sendable {
    case stdout
    case csv(URL)
    case json(URL)
}

/// Protocol for logging training metrics.
public protocol Logger: AnyObject {
    /// Records a scalar value.
    ///
    /// - Parameters:
    ///   - key: The metric key.
    ///   - value: The scalar value.
    func record(_ key: String, value: Double)

    /// Records a string value.
    ///
    /// - Parameters:
    ///   - key: The metric key.
    ///   - value: The string value.
    func record(_ key: String, value: String)

    /// Writes all recorded values to configured outputs.
    ///
    /// - Parameter step: The current timestep.
    func dump(step: Int)

    /// Retrieves the latest recorded value for a key.
    ///
    /// - Parameter key: The metric key.
    /// - Returns: The latest value, or nil if not recorded.
    func getLatest(_ key: String) -> Double?
}

/// Standard logger implementation supporting multiple output formats.
public final class StandardLogger: Logger {
    private var outputs: [LogFormat]
    private var currentValues: [String: LogValue] = [:]
    private var history: [String: [(step: Int, value: Double)]] = [:]
    private var csvHeaders: [URL: [String]] = [:]
    private let onError: @Sendable (any Error) -> Void
    private var failedFiles: Set<URL> = []

    private enum LogValue {
        case scalar(Double)
        case string(String)
    }

    /// Creates a standard logger with specified outputs.
    ///
    /// - Parameters:
    ///   - outputs: The output formats to use.
    ///   - onError: Called when a file can't be written, once for each file. Prints the error by
    ///     default.
    public init(
        outputs: [LogFormat] = [.stdout],
        onError: @escaping @Sendable (any Error) -> Void = {
            print("Failed to write the log: \($0.localizedDescription)")
        }
    ) {
        self.outputs = outputs
        self.onError = onError
    }

    public func record(_ key: String, value: Double) {
        currentValues[key] = .scalar(value)
    }

    public func record(_ key: String, value: String) {
        currentValues[key] = .string(value)
    }

    public func dump(step: Int) {
        for output in outputs {
            switch output {
            case .stdout:
                printToStdout(step: step)
            case .csv(let url):
                appendToCSV(url: url, step: step)
            case .json(let url):
                appendToJSON(url: url, step: step)
            }
        }

        for (key, value) in currentValues {
            if case .scalar(let v) = value {
                history[key, default: []].append((step, v))
            }
        }

        currentValues.removeAll()
    }

    public func getLatest(_ key: String) -> Double? {
        if let value = currentValues[key], case .scalar(let v) = value {
            return v
        }
        return history[key]?.last?.value
    }

    /// Returns the full history for a given key.
    ///
    /// - Parameter key: The metric key.
    /// - Returns: Array of (step, value) tuples.
    public func getHistory(_ key: String) -> [(step: Int, value: Double)] {
        history[key] ?? []
    }

    private func printToStdout(step: Int) {
        var lines: [String] = []
        lines.append("-" * 40)
        lines.append(
            "| \("timestep".padding(toLength: 20, withPad: " ", startingAt: 0)) | \(String(step).padding(toLength: 14, withPad: " ", startingAt: 0)) |"
        )

        let sortedKeys = currentValues.keys.sorted()
        for key in sortedKeys {
            guard let value = currentValues[key] else { continue }
            let displayKey = key.padding(toLength: 20, withPad: " ", startingAt: 0)
            let displayValue: String
            switch value {
            case .scalar(let v):
                displayValue = formatNumber(v).padding(toLength: 14, withPad: " ", startingAt: 0)
            case .string(let s):
                displayValue = s.padding(toLength: 14, withPad: " ", startingAt: 0)
            }
            lines.append("| \(displayKey) | \(displayValue) |")
        }

        lines.append("-" * 40)
        print(lines.joined(separator: "\n"))
    }

    private func appendToCSV(url: URL, step: Int) {
        do {
            let scalarValues = currentValues.compactMapValues { value -> Double? in
                if case .scalar(let scalar) = value { return scalar }
                return nil
            }
            let headers: [String]
            if let existing = csvHeaders[url] {
                let added = scalarValues.keys.filter { !existing.contains($0) }.sorted()
                headers = existing + added
                if !added.isEmpty {
                    let lines = try String(contentsOf: url, encoding: .utf8)
                        .split(separator: "\n", omittingEmptySubsequences: true)
                    let header = (["step"] + headers.map(csvEscaped)).joined(separator: ",")
                    let padding = String(repeating: ",", count: added.count)
                    let rows = lines.dropFirst().map { String($0) + padding }
                    try ([header] + rows).joined(separator: "\n")
                        .appending("\n")
                        .write(to: url, atomically: true, encoding: .utf8)
                    csvHeaders[url] = headers
                }
            } else {
                headers = scalarValues.keys.sorted()
                let header = (["step"] + headers.map(csvEscaped)).joined(separator: ",") + "\n"
                try header.write(to: url, atomically: true, encoding: .utf8)
                csvHeaders[url] = headers
            }

            let fields = headers.map { scalarValues[$0].map(formatNumber) ?? "" }
            let row = ([String(step)] + fields).joined(separator: ",") + "\n"
            let handle = try FileHandle(forWritingTo: url)
            defer { try? handle.close() }
            try handle.seekToEnd()
            try handle.write(contentsOf: Data(row.utf8))
        } catch {
            report(error, for: url)
        }
    }

    private func csvEscaped(_ value: String) -> String {
        guard value.contains(",") || value.contains("\"") || value.contains("\n") else {
            return value
        }
        return "\"\(value.replacingOccurrences(of: "\"", with: "\"\""))\""
    }

    private func appendToJSON(url: URL, step: Int) {
        var entry: [String: Any] = ["step": step]
        for (key, value) in currentValues {
            switch value {
            case .scalar(let v):
                // JSON has no infinity or NaN, and JSONSerialization stops the process for them.
                entry[key] = v.isFinite ? v : String(v)
            case .string(let s):
                entry[key] = s
            }
        }

        do {
            let data = try JSONSerialization.data(withJSONObject: entry)
            let line = data + Data("\n".utf8)

            if FileManager.default.fileExists(atPath: url.path) {
                let handle = try FileHandle(forWritingTo: url)
                defer { try? handle.close() }
                try handle.seekToEnd()
                try handle.write(contentsOf: line)
            } else {
                try line.write(to: url, options: .atomic)
            }
        } catch {
            report(error, for: url)
        }
    }

    private func report(_ error: any Error, for url: URL) {
        if failedFiles.insert(url).inserted { onError(error) }
    }

    private func formatNumber(_ value: Double) -> String {
        if abs(value) >= 1e6 || (abs(value) < 1e-3 && value != 0) {
            return String(format: "%.3e", value)
        } else if value == floor(value) && abs(value) < 1e6 {
            return String(format: "%.0f", value)
        } else {
            return String(format: "%.4f", value)
        }
    }
}

extension String {
    fileprivate static func * (lhs: String, rhs: Int) -> String {
        String(repeating: lhs, count: rhs)
    }
}
