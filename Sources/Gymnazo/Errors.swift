import Foundation

/// Errors thrown by environments, wrappers, spaces and algorithms.
public enum GymnazoError: Error, LocalizedError, Sendable, Equatable {
    case unregisteredEnvironment(id: String)
    case invalidRecordBufferLength(Int)
    case invalidMaxEpisodeSteps(Int)
    case invalidNumEnvs(Int)
    case invalidActionType(expected: String, actual: String)
    case invalidObservationType(expected: String, actual: String)
    case invalidObservationSpace
    case invalidEnvironmentType(expected: String, actual: String)
    case invalidAction(String)
    case invalidState(String)
    case invalidConfiguration(String)
    case operationFailed(String)
    case actionOutsideSpace(envId: String?)
    case observationOutsideSpace(envId: String?)
    case stepBeforeReset
    case renderBeforeReset
    case vectorEnvClosed
    case vectorEnvActionCountMismatch(expected: Int, actual: Int)
    case vectorEnvNeedsReset(index: Int)
    case vectorEnvUnsupportedActionType(actual: String)
    case vectorEnvUnsupportedObservationType(actual: String)
    case vectorEnvIncompatibleObservationShape(index: Int, expected: [Int], actual: [Int])
    case missingMaxEpisodeSteps
    case invalidFrameSkip(Int)
    case invalidStackSize(Int)
    case invalidResizeShape
    case invalidStatsKey(String)
    case invalidMap(String)
    case unsupportedSpaceOperation(operation: String, spaceType: String)
    case invalidSampleType(operation: String, expected: String, actual: String)
    case invalidSampleCount(operation: String, expected: Int, actual: Int)
    case missingSampleKey(String)
    case invalidFeatureExtractorConfiguration(config: String, observationSpace: String)
    case unsupportedDistributionSpace(spaceType: String)
    case invalidPolicyActionSpace(operation: String, expected: String, actual: String)
    /// The platform can't run what was asked for, such as MLX in the iOS Simulator.
    case unsupportedPlatform(String)

    /// A description of the error.
    public var errorDescription: String? {
        switch self {
        case .unregisteredEnvironment(let id):
            return "No environment is registered with the ID \"\(id)\". "
                + "Gymnazo.printRegistry() lists the ones that are."
        case .invalidRecordBufferLength(let length):
            return "The episode statistics buffer length must be positive, got \(length)."
        case .invalidMaxEpisodeSteps(let steps):
            return "The maximum number of episode steps must be positive, got \(steps)."
        case .invalidNumEnvs(let count):
            return "The number of environments must be positive, got \(count)."
        case .invalidActionType(let expected, let actual):
            return "Expected an action or action space of type \(expected), got \(actual)."
        case .invalidObservationType(let expected, let actual):
            return "Expected an observation of type \(expected), got \(actual)."
        case .invalidObservationSpace:
            return "The observation space doesn't support this operation."
        case .invalidEnvironmentType(let expected, let actual):
            return "Expected an environment of type \(expected), got \(actual)."
        case .invalidAction(let reason), .invalidState(let reason),
            .invalidConfiguration(let reason), .operationFailed(let reason),
            .unsupportedPlatform(let reason):
            return reason
        case .actionOutsideSpace(let id):
            return "The action is outside the action space\(Self.owner(id))."
        case .observationOutsideSpace(let id):
            return "The observation is outside the observation space\(Self.owner(id))."
        case .stepBeforeReset:
            return "Call reset() before step(_:)."
        case .renderBeforeReset:
            return "Call reset() before render()."
        case .vectorEnvClosed:
            return "The vector environment is closed."
        case .vectorEnvActionCountMismatch(let expected, let actual):
            return "The vector environment needs \(expected) actions, one for each environment, "
                + "got \(actual)."
        case .vectorEnvNeedsReset(let index):
            return "Environment \(index) of the vector finished its episode and needs a reset."
        case .vectorEnvUnsupportedActionType(let actual):
            return "The vector environment doesn't support actions of type \(actual)."
        case .vectorEnvUnsupportedObservationType(let actual):
            return "The vector environment doesn't support observations of type \(actual)."
        case .vectorEnvIncompatibleObservationShape(let index, let expected, let actual):
            return "Environment \(index) of the vector has observations with shape \(actual), "
                + "but the first one has shape \(expected)."
        case .missingMaxEpisodeSteps:
            return "The environment has no maximum number of episode steps. Pass one."
        case .invalidFrameSkip(let skip):
            return "A frame skip of \(skip) is too small."
        case .invalidStackSize(let size):
            return "A frame stack size of \(size) is too small."
        case .invalidResizeShape:
            return "Resizing needs a positive target size and a Box space of rank 2 or more."
        case .invalidStatsKey(let key):
            return "The info already has a value for the statistics key \"\(key)\"."
        case .invalidMap(let reason):
            return "Invalid map: \(reason)"
        case .unsupportedSpaceOperation(let operation, let spaceType):
            return "\(spaceType) spaces don't support \(operation)."
        case .invalidSampleType(let operation, let expected, let actual):
            return "\(operation) expected a sample of type \(expected), got \(actual)."
        case .invalidSampleCount(let operation, let expected, let actual):
            return "\(operation) expected \(expected) values, got \(actual)."
        case .missingSampleKey(let key):
            return "The sample has no value for the key \"\(key)\"."
        case .invalidFeatureExtractorConfiguration(let config, let observationSpace):
            return "The \(config) features extractor doesn't support \(observationSpace) "
                + "observations."
        case .unsupportedDistributionSpace(let spaceType):
            return "No action distribution supports \(spaceType) spaces."
        case .invalidPolicyActionSpace(let operation, let expected, let actual):
            return "\(operation) needs an action space of type \(expected), got \(actual)."
        }
    }

    private static func owner(_ id: String?) -> String {
        id.map { " of \($0)" } ?? ""
    }
}
