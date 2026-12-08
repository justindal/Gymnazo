import Foundation

/// Callback for saving model checkpoints at regular intervals.
///
/// Pass it to an algorithm's `learn` to save directories the algorithm can load again.
public final class CheckpointCallback: Callback {
    /// Timesteps between checkpoints.
    public let saveFreq: Int
    /// The folder checkpoints are written to.
    public let savePath: URL
    /// The prefix of each checkpoint name.
    public let namePrefix: String
    /// Verbosity level: 0 for none, 1 for info.
    public let verbose: Int

    private var save: ((URL) throws -> Void)?
    private var fileExtension = ""
    private var lastSaveTimestep: Int = 0
    private var checkpointCount: Int = 0

    /// Number of checkpoints saved.
    public var savedCount: Int { checkpointCount }

    /// Creates a callback that saves the agent passed to `learn`.
    ///
    /// Each checkpoint is a directory without the replay buffer.
    ///
    /// - Parameters:
    ///   - saveFreq: Save every N timesteps.
    ///   - savePath: Directory to save checkpoints.
    ///   - namePrefix: Prefix for checkpoint names.
    ///   - verbose: Verbosity level (0=silent, 1=info).
    public init(
        saveFreq: Int,
        savePath: URL,
        namePrefix: String = "model",
        verbose: Int = 1
    ) {
        self.saveFreq = saveFreq
        self.savePath = savePath
        self.namePrefix = namePrefix
        self.verbose = verbose
    }

    /// Creates a callback that saves a given policy's weights, for custom training loops.
    ///
    /// - Parameters:
    ///   - policy: The policy to save.
    ///   - saveFreq: Save every N timesteps.
    ///   - savePath: Directory to save checkpoints.
    ///   - namePrefix: Prefix for checkpoint filenames.
    ///   - verbose: Verbosity level (0=silent, 1=info).
    public init<P: Policy>(
        policy: P,
        saveFreq: Int,
        savePath: URL,
        namePrefix: String = "model",
        verbose: Int = 1
    ) {
        self.saveFreq = saveFreq
        self.savePath = savePath
        self.namePrefix = namePrefix
        self.verbose = verbose
        self.save = { try policy.save(to: $0) }
        self.fileExtension = ".safetensors"
    }

    public func onAttach(to agent: TrainingAgent) {
        if save == nil { save = { try agent.save(to: $0) } }
    }

    public func onTrainingStart(locals: CallbackLocals) {
        lastSaveTimestep = locals.numTimesteps
        do {
            try FileManager.default.createDirectory(at: savePath, withIntermediateDirectories: true)
        } catch {
            if verbose >= 1 {
                print("Failed to create checkpoint directory: \(error)")
            }
        }
    }

    public func onStep(locals: CallbackLocals) -> Bool {
        guard let save, locals.numTimesteps - lastSaveTimestep >= saveFreq else {
            return true
        }

        lastSaveTimestep = locals.numTimesteps
        checkpointCount += 1

        let filename = "\(namePrefix)_\(locals.numTimesteps)_steps\(fileExtension)"
        let fileURL = savePath.appendingPathComponent(filename)

        do {
            try save(fileURL)
            if verbose >= 1 {
                print("Saved checkpoint: \(filename)")
            }
        } catch {
            if verbose >= 1 {
                print("Failed to save checkpoint: \(error)")
            }
        }

        return true
    }
}

/// Callback for saving the model only when it improves.
public final class BestModelCallback: Callback {
    /// The folder checkpoints are written to.
    public let savePath: URL
    /// Verbosity level: 0 for none, 1 for info.
    public let verbose: Int

    private var bestValue: Double = -.infinity
    private var bestSavedValue: Double = -.infinity
    private let valueProvider: () -> Double?
    private let saveAction: (URL) throws -> Void

    /// Creates a best model callback.
    ///
    /// - Parameters:
    ///   - savePath: Path to save the best model.
    ///   - valueProvider: Closure that returns the current metric value.
    ///   - saveAction: Closure that performs the save operation.
    ///   - verbose: Verbosity level.
    public init(
        savePath: URL,
        valueProvider: @escaping () -> Double?,
        saveAction: @escaping (URL) throws -> Void,
        verbose: Int = 1
    ) {
        self.savePath = savePath
        self.valueProvider = valueProvider
        self.saveAction = saveAction
        self.verbose = verbose
    }

    public func onStep(locals: CallbackLocals) -> Bool {
        guard let currentValue = valueProvider() else { return true }

        bestValue = max(bestValue, currentValue)
        if currentValue > bestSavedValue {
            do {
                try saveAction(savePath)
                bestSavedValue = currentValue
                if verbose >= 1 {
                    print(
                        "New best saved value: \(String(format: "%.4f", currentValue)). Model saved."
                    )
                }
            } catch {
                if verbose >= 1 {
                    print("Failed to save best model: \(error)")
                }
            }
        }

        return true
    }

    /// The current best value.
    public var best: Double { bestValue }
}
