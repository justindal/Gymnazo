import MLX

/// Starts gradient steps without waiting for them and keeps the metrics of the latest round.
///
/// Waiting after every step would leave the GPU idle while the next step is prepared. Reading a
/// round's metrics waits as well, so each round is reported when the next one has been started.
struct GradientRounds {
    /// Two steps keep the GPU busy. More would hold their memory for no gain.
    private static let maxRunningSteps = 2

    private var runningLosses: [MLXArray] = []
    private var unreported: (() -> [String: Double])?

    /// Starts one gradient step, after waiting for an earlier one when too many are running.
    ///
    /// - Parameters:
    ///   - state: Everything the step changes, so that no unevaluated graph is left behind.
    ///   - loss: An output of the step, used to wait for it.
    mutating func start(_ state: [Any], loss: MLXArray) throws {
        if runningLosses.count == Self.maxRunningSteps {
            try MLXEval.evaluate(runningLosses.removeFirst())
        }
        try withError { asyncEval(state) }
        runningLosses.append(loss)
    }

    /// Stores the metrics of the round that was just started and returns the previous round's.
    mutating func exchangeMetrics(_ metrics: @escaping () -> [String: Double])
        -> [String: Double]?
    {
        defer { unreported = metrics }
        return unreported?()
    }

    /// Waits for every running step and returns the last round's metrics.
    mutating func finish() throws -> [String: Double]? {
        try MLXEval.evaluate(runningLosses)
        runningLosses = []
        defer { unreported = nil }
        return unreported?()
    }
}
