import Foundation

/// Linear learning rate schedule that decays from initial to final value.
public struct LinearSchedule: LearningRateSchedule, Codable, Sendable {
    /// The rate at the start of training.
    public let initialValue: Double
    /// The rate at the end of training.
    public let finalValue: Double

    /// Creates a linear learning rate schedule.
    ///
    /// - Parameters:
    ///   - initialValue: Starting learning rate.
    ///   - finalValue: Ending learning rate.
    public init(initialValue: Double, finalValue: Double = 0) {
        self.initialValue = initialValue
        self.finalValue = finalValue
    }

    public func value(at progressRemaining: Double) -> Double {
        finalValue + progressRemaining * (initialValue - finalValue)
    }
}

/// Exponential learning rate schedule.
public struct ExponentialSchedule: LearningRateSchedule, Codable, Sendable {
    /// The rate at the start of training.
    public let initialValue: Double
    /// The factor applied as training progresses.
    public let decayRate: Double

    /// Creates an exponential learning rate schedule.
    ///
    /// - Parameters:
    ///   - initialValue: Starting learning rate.
    ///   - decayRate: Decay rate per progress unit.
    public init(initialValue: Double, decayRate: Double = 0.99) {
        self.initialValue = initialValue
        self.decayRate = decayRate
    }

    public func value(at progressRemaining: Double) -> Double {
        let progressDone = 1.0 - progressRemaining
        return initialValue * pow(decayRate, progressDone * 100)
    }
}

/// Step learning rate schedule that reduces at specified milestones.
public struct StepSchedule: LearningRateSchedule, Codable, Sendable {
    /// The rate at the start of training.
    public let initialValue: Double
    /// Fractions of training done at which the rate is multiplied by ``gamma``, in descending order.
    public let milestones: [Double]
    /// The factor applied at each milestone.
    public let gamma: Double

    /// Creates a step learning rate schedule.
    ///
    /// - Parameters:
    ///   - initialValue: Starting learning rate.
    ///   - milestones: Progress values (0-1) at which to reduce LR.
    ///   - gamma: Multiplicative factor for each step.
    public init(initialValue: Double, milestones: [Double], gamma: Double = 0.1) {
        self.initialValue = initialValue
        self.milestones = milestones.sorted(by: >)
        self.gamma = gamma
    }

    public func value(at progressRemaining: Double) -> Double {
        let progressDone = 1.0 - progressRemaining
        var lr = initialValue
        for milestone in milestones {
            if progressDone >= milestone {
                lr *= gamma
            }
        }
        return lr
    }
}

/// Cosine annealing learning rate schedule.
public struct CosineAnnealingSchedule: LearningRateSchedule, Codable, Sendable {
    /// The rate at the start of training.
    public let initialValue: Double
    /// The rate at the end of training.
    public let minValue: Double

    /// Creates a cosine annealing learning rate schedule.
    ///
    /// - Parameters:
    ///   - initialValue: Starting learning rate.
    ///   - minValue: Minimum learning rate.
    public init(initialValue: Double, minValue: Double = 0) {
        self.initialValue = initialValue
        self.minValue = minValue
    }

    public func value(at progressRemaining: Double) -> Double {
        let progressDone = 1.0 - progressRemaining
        return minValue + 0.5 * (initialValue - minValue) * (1 + cos(Double.pi * progressDone))
    }
}

/// Warmup learning rate schedule that linearly increases then follows another schedule.
public struct WarmupSchedule: LearningRateSchedule {
    /// The schedule followed after warmup. It starts from its initial value when warmup ends.
    public let baseSchedule: any LearningRateSchedule
    /// The fraction of training spent warming up.
    public let warmupFraction: Double
    /// The rate at the start of warmup.
    public let warmupInitialValue: Double

    /// Creates a warmup learning rate schedule.
    ///
    /// - Parameters:
    ///   - baseSchedule: Schedule to follow after warmup.
    ///   - warmupFraction: Fraction of training for warmup (0-1).
    ///   - warmupInitialValue: Initial value during warmup.
    public init(
        baseSchedule: any LearningRateSchedule,
        warmupFraction: Double = 0.05,
        warmupInitialValue: Double = 0
    ) {
        self.baseSchedule = baseSchedule
        self.warmupFraction = warmupFraction
        self.warmupInitialValue = warmupInitialValue
    }

    public func value(at progressRemaining: Double) -> Double {
        let progressDone = 1.0 - progressRemaining

        if progressDone < warmupFraction {
            let warmupProgress = progressDone / warmupFraction
            let targetValue = baseSchedule.value(at: 1.0)
            return warmupInitialValue + warmupProgress * (targetValue - warmupInitialValue)
        }

        guard warmupFraction < 1.0 else { return baseSchedule.value(at: 1.0) }
        let adjustedProgress = (progressDone - warmupFraction) / (1.0 - warmupFraction)
        return baseSchedule.value(at: 1.0 - adjustedProgress)
    }
}

/// Callable wrapper for learning rate schedules.
public struct ScheduleFunction: LearningRateSchedule {
    private let function: @Sendable (Double) -> Double

    /// Creates a schedule from a function of the remaining training progress, from 1 to 0.
    public init(_ function: @escaping @Sendable (Double) -> Double) {
        self.function = function
    }

    public func value(at progressRemaining: Double) -> Double {
        function(progressRemaining)
    }

    /// Returns the rate for the remaining training progress.
    public func callAsFunction(_ progressRemaining: Double) -> Double {
        function(progressRemaining)
    }
}
