import MLX
import MLXNN

@inline(__always)
private func convOut(
    _ input: Int,
    _ kernel: Int,
    _ stride: Int,
    _ padding: Int = 0
) -> Int {
    return (input + 2 * padding - kernel) / stride + 1
}

/// CNN from DQN Nature paper:
/// Mnih, Volodymyr, et al.
/// "Human-level control through deep reinforcement learning."
/// Nature 518.7540 (2015)
/// `NatureCNN` is a convolutional feature extractor intended for image observations.
/// It maps an input image tensor to a fixed-size latent feature vector.
public final class NatureCNN: Module, UnaryLayer, FeaturesExtractor {
    public let featuresDim: Int
    private let normalizedImage: Bool
    private let expectedShape: [Int]
    private let nFlatten: Int

    @ModuleInfo private var cnn: Sequential
    @ModuleInfo private var head: Sequential

    /// Creates the network.
    ///
    /// - Parameters:
    ///   - observationSpace: The observation space of the environment. Must be a ``Box`` with 3 dimensions `[H, W, C]`.
    ///   - featuresDim: Number of features extracted, the number of units in the final linear layer.
    ///   - normalizedImage: Whether to assume the image is already normalized. If `true`, only the
    ///     shape is validated. If `false`, the space must use `uint8` pixel values in `[0, 255]`.
    public init(
        observationSpace: Box,
        featuresDim: Int = 512,
        normalizedImage: Bool = false
    ) {
        precondition(featuresDim > 0)
        self.featuresDim = featuresDim
        self.normalizedImage = normalizedImage

        guard let shape = observationSpace.shape, shape.count == 3 else {
            preconditionFailure("Shape should be [H, W, C].")
        }

        self.expectedShape = shape

        let h = shape[0]
        let w = shape[1]
        let c = shape[2]
        precondition(h > 0 && w > 0 && c > 0)

        if !normalizedImage {
            precondition(
                observationSpace.dtype == .uint8,
                "Expected type .uint8."
            )
        }

        self.cnn = Sequential {
            Conv2d(
                inputChannels: c,
                outputChannels: 32,
                kernelSize: 8,
                stride: 4,
                padding: 0
            )
            ReLU()
            Conv2d(
                inputChannels: 32,
                outputChannels: 64,
                kernelSize: 4,
                stride: 2,
                padding: 0
            )
            ReLU()
            Conv2d(
                inputChannels: 64,
                outputChannels: 64,
                kernelSize: 3,
                stride: 1,
                padding: 0
            )
            ReLU()
        }

        let h3 = Self.outputSize(h)
        let w3 = Self.outputSize(w)
        precondition(
            h3 > 0 && w3 > 0,
            "Input image too small for NatureCNN convolutions (need at least 36x36)."
        )

        let nFlatten = 64 * h3 * w3

        self.head = Sequential {
            Linear(nFlatten, featuresDim)
            ReLU()
        }

        self.nFlatten = nFlatten

        super.init()
    }

    /// The length of an image side after the three convolutions.
    private static func outputSize(_ side: Int) -> Int {
        convOut(convOut(convOut(side, 8, 4), 4, 2), 3, 1)
    }

    /// Throws when the images in `space` are too small for the convolutions.
    static func requireSupportedImage(_ space: Box) throws {
        guard let shape = space.shape, shape.count == 3, shape[2] > 0,
            outputSize(shape[0]) > 0, outputSize(shape[1]) > 0
        else {
            throw GymnazoError.invalidConfiguration(
                "NatureCNN needs [height, width, channels] images of at least 36 by 36 pixels, "
                    + "got \(space.shape ?? []). Use the .flatten features extractor for smaller ones.")
        }
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let s = x.shape
        let batched: Bool

        if s == self.expectedShape {
            batched = false
        } else if s.count == 4 && Array(s.dropFirst()) == expectedShape {
            batched = true
        } else {
            preconditionFailure(
                "NatureCNN got shape \(s), expected \(expectedShape) or [N, \(expectedShape.map(String.init).joined(separator: ", "))]."
            )
        }

        var xf = x.asType(.float32)

        if !normalizedImage {
            xf = xf / 255.0
        }

        if !batched {
            xf = xf.reshaped([1] + expectedShape)
        }

        var y = cnn(xf)

        precondition(
            y.shape.count == 4,
            "Conv output should have shape [N, H', W', 64] but got \(y.shape)."
        )
        let b = y.shape[0]

        y = y.reshaped([b, nFlatten])

        let result = head(y)

        if !batched {
            return result.squeezed(axis: 0)
        }
        return result
    }
}
