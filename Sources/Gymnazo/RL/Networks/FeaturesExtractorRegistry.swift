import MLX
import MLXNN
import Synchronization

/// The features extractors that agents can use by name.
///
/// Register your own network, then select it with ``FeaturesExtractorConfig/custom(_:)``:
///
/// ```swift
/// FeaturesExtractorRegistry.register("snake") { _ in SnakeNetwork() }
/// let policyConfig = DQNPolicyConfig(featuresExtractor: .custom("snake"))
/// ```
///
/// A checkpoint contains the name and the weights, but not the network's code. Register the network
/// under the same name before you load the agent, for example when your app starts.
public enum FeaturesExtractorRegistry {
    /// Creates a network for an observation space.
    ///
    /// An agent calls it once for each network that needs its own extractor, such as the actor, the
    /// critic and their targets, so it has to return a new network each time.
    public typealias Builder =
        @Sendable (_ observationSpace: any Space) throws -> any FeaturesExtractor

    private static let builders = Mutex<[String: Builder]>([:])

    /// The registered names.
    public static var names: [String] {
        builders.withLock { $0.keys.sorted() }
    }

    /// Registers a features extractor, replacing one with the same name.
    ///
    /// - Parameters:
    ///   - name: The name for ``FeaturesExtractorConfig/custom(_:)``. Checkpoints contain it.
    ///   - builder: Creates the network for an observation space.
    public static func register(_ name: String, builder: @escaping Builder) {
        builders.withLock { $0[name] = builder }
    }

    /// Creates the extractor registered as `name`, and throws unless agents can train it.
    static func make(
        _ name: String, observationSpace: any Space, normalizeImages: Bool
    ) throws -> any FeaturesExtractor {
        guard let builder = builders.withLock({ $0[name] }) else {
            throw GymnazoError.invalidConfiguration(
                "No features extractor is registered as \"\(name)\". Call "
                    + "FeaturesExtractorRegistry.register(_:builder:) before you create or load "
                    + "the agent.")
        }
        let extractor = try builder(observationSpace)
        try checkLayers(of: extractor, name: name)
        try checkOutput(
            of: extractor, name: name, observationSpace: observationSpace,
            normalizeImages: normalizeImages)
        return extractor
    }

    /// Throws for layers that would silently not train.
    private static func checkLayers(of extractor: any FeaturesExtractor, name: String) throws {
        for (path, layer) in extractor.namedModules() {
            guard !path.split(separator: ".").contains(where: { $0.hasPrefix("_") }) else {
                throw GymnazoError.invalidConfiguration(
                    "Rename \"\(path)\" in the features extractor \"\(name)\". MLX doesn't train "
                        + "or save layers whose names start with an underscore.")
            }
            guard !(layer is Dropout || layer is Dropout2d || layer is Dropout3d) else {
                throw GymnazoError.invalidConfiguration(
                    "Remove the dropout layer \"\(path)\" from the features extractor "
                        + "\"\(name)\". Training steps are compiled, so it would drop the same "
                        + "features every time.")
            }
        }
    }

    /// Throws unless a batch of two observations gives two rows of `featuresDim` features.
    ///
    /// This only builds the computation, so MLX doesn't run it.
    private static func checkOutput(
        of extractor: any FeaturesExtractor, name: String, observationSpace: any Space,
        normalizeImages: Bool
    ) throws {
        let input = [2] + (observationSpace.shape ?? [])
        let dtype = observationSpace.dtype ?? .float32
        let expected = [2, extractor.featuresDim]
        let output: [Int]
        do {
            output = try withError {
                extractor.train(false)
                defer { extractor.train(true) }
                let observations = MLX.zeros(
                    input, dtype: normalizeImages && dtype == .uint8 ? .float32 : dtype)
                return extractor(observations).shape
            }
        } catch {
            throw GymnazoError.invalidConfiguration(
                "The features extractor \"\(name)\" failed on observations with shape \(input): "
                    + error.localizedDescription)
        }
        guard output == expected else {
            throw GymnazoError.invalidConfiguration(
                "The features extractor \"\(name)\" has to turn observations with shape \(input) "
                    + "into features with shape \(expected), but returned \(output).")
        }
    }
}
